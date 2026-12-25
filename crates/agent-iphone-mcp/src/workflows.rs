//! Dynamic workflow loading (`phone_manage_workflows`), `notifications/tools/list_changed`
//! notification helper, and Codex `ui://agent-iphone/live-mirror` MCP Apps sidebar resource
//! with a 5-second frame lease helper.

use std::collections::BTreeSet;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::schemas::McpToolDefinition;

/// Canonical MCP App resource URI for the live iPhone mirror sidebar.
pub const LIVE_MIRROR_RESOURCE_URI: &str = "ui://agent-iphone/live-mirror";
/// Canonical MCP resource URI for live Darwin push notification events (`resources/subscribe`).
pub const DARWIN_EVENTS_RESOURCE_URI: &str = "iphone://events/darwin";
/// Default frame lease duration for the Codex/IDE live mirror sidebar (5 seconds).
pub const DEFAULT_FRAME_LEASE_SECS: u64 = 5;

/// Toggleable MCP workflow groups for dynamic tool surface management.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkflowGroup {
    Core,
    Input,
    Vision,
    Safety,
    Diagnostics,
    Audio,
}

impl WorkflowGroup {
    pub const ALL: [WorkflowGroup; 6] = [
        Self::Core,
        Self::Input,
        Self::Vision,
        Self::Safety,
        Self::Diagnostics,
        Self::Audio,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Core => "core",
            Self::Input => "input",
            Self::Vision => "vision",
            Self::Safety => "safety",
            Self::Diagnostics => "diagnostics",
            Self::Audio => "audio",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "core" => Ok(Self::Core),
            "input" => Ok(Self::Input),
            "vision" => Ok(Self::Vision),
            "safety" => Ok(Self::Safety),
            "diagnostics" | "diag" => Ok(Self::Diagnostics),
            "audio" => Ok(Self::Audio),
            other => Err(format!(
                "Unknown workflow group {other:?}; expected one of: core, input, vision, safety, diagnostics, audio"
            )),
        }
    }

    pub const fn description(self) -> &'static str {
        match self {
            Self::Core => {
                "Device discovery, status, capabilities, installed apps, icons, connect, and workflow manager"
            }
            Self::Input => {
                "HID actions, app/URL/location/appearance controls, batches, flows, macros, UI exploration, VLM sub-agent pilot, QuickJS scripts, file push/pull/list, and DND/Focus control"
            }
            Self::Vision => {
                "Screen observation, OCR/SoM, accessibility tree read/find/ax, wait, and recording"
            }
            Self::Safety => {
                "Control lock coordination, human pause, Face ID/PIN auth wait, ready wait, and secret injection"
            }
            Self::Diagnostics => {
                "Workstation/device doctor (with zero-config Cryptex DDI), redacted diagnose reports, pcapd traffic capture, Wi-Fi HTTPS MITM proxy, structured Live Activities, rich WebView inspection, screen history, syslog streaming, and crash reports"
            }
            Self::Audio => {
                "System audio perception with -50 dB RMS silence gate and local whisper.cpp transcription"
            }
        }
    }
}

/// Map an MCP tool name to its owning [`WorkflowGroup`].
pub fn tool_workflow_group(tool_name: &str) -> WorkflowGroup {
    match tool_name {
        "phone_devices"
        | "phone_capabilities"
        | "phone_status"
        | "phone_apps"
        | "phone_icons"
        | "phone_connect"
        | "phone_manage_workflows"
        | "phone_canvas"
        | "phone_describe" => WorkflowGroup::Core,

        "phone_act" | "phone_batch" | "phone_script" | "phone_eval" | "phone_push"
        | "phone_pull" | "phone_dnd" => WorkflowGroup::Input,

        "phone_observe" | "phone_ax" | "phone_read" | "phone_find" | "phone_wait"
        | "phone_record" => WorkflowGroup::Vision,

        "phone_control_lock" | "phone_pause" | "phone_wait_auth" | "phone_wait_ready"
        | "phone_fill_secret" | "phone_control" => WorkflowGroup::Safety,

        "phone_doctor" | "phone_diagnose" | "phone_syslog" | "phone_crashes" => {
            WorkflowGroup::Diagnostics
        }

        "phone_audio" => WorkflowGroup::Audio,

        _ => WorkflowGroup::Core,
    }
}

/// Thread-safe registry tracking which [`WorkflowGroup`] sets are currently active.
///
/// All 6 workflow groups are enabled by default for 100% backward compatibility.
/// `phone_manage_workflows` always remains callable so an agent can never lock itself out.
#[derive(Debug)]
pub struct WorkflowRegistry {
    enabled: Mutex<BTreeSet<WorkflowGroup>>,
}

impl Default for WorkflowRegistry {
    fn default() -> Self {
        Self::all_enabled()
    }
}

impl WorkflowRegistry {
    pub fn all_enabled() -> Self {
        Self {
            enabled: Mutex::new(WorkflowGroup::ALL.into_iter().collect()),
        }
    }

    pub fn with_enabled(groups: impl IntoIterator<Item = WorkflowGroup>) -> Self {
        Self {
            enabled: Mutex::new(groups.into_iter().collect()),
        }
    }

    pub fn enabled_groups(&self) -> Vec<WorkflowGroup> {
        self.enabled
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .copied()
            .collect()
    }

    pub fn enable(&self, groups: &[WorkflowGroup]) -> bool {
        let mut guard = self.enabled.lock().unwrap_or_else(|e| e.into_inner());
        let mut changed = false;
        for &g in groups {
            if guard.insert(g) {
                changed = true;
            }
        }
        changed
    }

    pub fn disable(&self, groups: &[WorkflowGroup]) -> bool {
        let mut guard = self.enabled.lock().unwrap_or_else(|e| e.into_inner());
        let mut changed = false;
        for &g in groups {
            if guard.remove(&g) {
                changed = true;
            }
        }
        changed
    }

    pub fn set_enabled(&self, groups: &[WorkflowGroup]) -> bool {
        let next: BTreeSet<WorkflowGroup> = groups.iter().copied().collect();
        let mut guard = self.enabled.lock().unwrap_or_else(|e| e.into_inner());
        if *guard == next {
            return false;
        }
        *guard = next;
        true
    }

    pub fn is_tool_enabled(&self, tool_name: &str) -> bool {
        if tool_name == "phone_manage_workflows" {
            return true;
        }
        let group = tool_workflow_group(tool_name);
        self.enabled
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&group)
    }

    pub fn filter_definitions(&self, all_tools: &[McpToolDefinition]) -> Vec<McpToolDefinition> {
        let guard = self.enabled.lock().unwrap_or_else(|e| e.into_inner());
        all_tools
            .iter()
            .filter(|t| {
                t.name == "phone_manage_workflows" || guard.contains(&tool_workflow_group(&t.name))
            })
            .cloned()
            .collect()
    }

    pub fn summary_json(&self, all_tools: &[McpToolDefinition]) -> Value {
        let guard = self.enabled.lock().unwrap_or_else(|e| e.into_inner());
        let workflows: Vec<Value> = WorkflowGroup::ALL
            .iter()
            .map(|&group| {
                let tools: Vec<&str> = all_tools
                    .iter()
                    .filter(|t| tool_workflow_group(&t.name) == group)
                    .map(|t| t.name.as_str())
                    .collect();
                serde_json::json!({
                    "name": group.as_str(),
                    "enabled": guard.contains(&group),
                    "description": group.description(),
                    "tool_count": tools.len(),
                    "tools": tools,
                })
            })
            .collect();
        let active_tools: Vec<&str> = all_tools
            .iter()
            .filter(|t| {
                t.name == "phone_manage_workflows" || guard.contains(&tool_workflow_group(&t.name))
            })
            .map(|t| t.name.as_str())
            .collect();
        serde_json::json!({
            "enabled_workflows": guard.iter().map(|g| g.as_str()).collect::<Vec<_>>(),
            "active_tool_count": active_tools.len(),
            "active_tools": active_tools,
            "workflows": workflows,
        })
    }
}

/// Build an MCP JSON-RPC 2.0 `notifications/tools/list_changed` notification payload.
pub fn tools_list_changed_notification() -> Value {
    serde_json::json!({
        "jsonrpc": "2.0",
        "method": "notifications/tools/list_changed"
    })
}

/// Active frame lease snapshot for the Codex/IDE `ui://agent-iphone/live-mirror` sidebar.
#[derive(Debug, Clone)]
pub struct FrameLease {
    pub lease_id: String,
    pub duration: Duration,
    pub granted_at: Instant,
    pub expires_at: Instant,
}

impl FrameLease {
    pub fn is_active(&self) -> bool {
        Instant::now() < self.expires_at
    }

    pub fn remaining_ms(&self) -> u64 {
        self.expires_at
            .saturating_duration_since(Instant::now())
            .as_millis() as u64
    }

    pub fn to_json(&self) -> Value {
        serde_json::json!({
            "lease_id": self.lease_id,
            "duration_secs": self.duration.as_secs(),
            "active": self.is_active(),
            "remaining_ms": self.remaining_ms(),
        })
    }
}

/// Manages a short-lived (default 5-second) frame lease for the `ui://agent-iphone/live-mirror`
/// MCP App sidebar so live frame capture automatically stops when the sidebar is closed.
#[derive(Debug)]
pub struct FrameLeaseManager {
    lease_duration: Duration,
    current: Mutex<Option<FrameLease>>,
    next_id: AtomicU64,
}

impl Default for FrameLeaseManager {
    fn default() -> Self {
        Self::new(Duration::from_secs(DEFAULT_FRAME_LEASE_SECS))
    }
}

impl FrameLeaseManager {
    pub fn new(lease_duration: Duration) -> Self {
        Self {
            lease_duration,
            current: Mutex::new(None),
            next_id: AtomicU64::new(1),
        }
    }

    /// Acquire a new 5-second frame lease or renew the active lease.
    pub fn acquire_or_renew(&self) -> FrameLease {
        let now = Instant::now();
        let seq = self.next_id.fetch_add(1, Ordering::Relaxed);
        let lease = FrameLease {
            lease_id: format!("lease-{seq}"),
            duration: self.lease_duration,
            granted_at: now,
            expires_at: now + self.lease_duration,
        };
        *self.current.lock().unwrap_or_else(|e| e.into_inner()) = Some(lease.clone());
        lease
    }

    /// Return the currently active frame lease, or `None` if expired or never acquired.
    pub fn current_lease(&self) -> Option<FrameLease> {
        let mut guard = self.current.lock().unwrap_or_else(|e| e.into_inner());
        match guard.as_ref() {
            Some(lease) if lease.is_active() => Some(lease.clone()),
            _ => {
                *guard = None;
                None
            }
        }
    }

    pub fn is_leased(&self) -> bool {
        self.current_lease().is_some()
    }

    pub fn revoke(&self) {
        *self.current.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

/// MCP `resources/list` descriptor for the live Darwin push notification stream (`iphone://events/darwin`).
pub fn darwin_events_resource_descriptor() -> Value {
    serde_json::json!({
        "uri": DARWIN_EVENTS_RESOURCE_URI,
        "name": "iPhone Darwin Push Events",
        "description": "Live Darwin push notification event stream (lockstate, hasBlankedScreen, keybag, frontmost app, ringer, installs) with MCP resources/subscribe updates.",
        "mimeType": "application/json",
    })
}

/// Build the MCP `resources/read` response payload for `iphone://events/darwin`.
pub fn build_darwin_events_resource_read(
    status: &Value,
    active_fleet_udids: &[String],
    timestamp_ms: u64,
) -> Value {
    let payload = serde_json::json!({
        "uri": DARWIN_EVENTS_RESOURCE_URI,
        "status": status,
        "active_fleet_udids": active_fleet_udids,
        "timestamp_ms": timestamp_ms,
    });
    serde_json::json!({
        "contents": [
            {
                "uri": DARWIN_EVENTS_RESOURCE_URI,
                "mimeType": "application/json",
                "text": serde_json::to_string_pretty(&payload).unwrap_or_else(|_| "{}".into()),
            }
        ]
    })
}

/// MCP `resources/list` descriptor for the Codex/IDE `ui://agent-iphone/live-mirror` MCP App.
pub fn live_mirror_resource_descriptor() -> Value {
    serde_json::json!({
        "uri": LIVE_MIRROR_RESOURCE_URI,
        "name": "iPhone Live Mirror",
        "description": "Codex/IDE MCP Apps live iPhone mirror sidebar with 5-second frame lease.",
        "mimeType": "text/html;profile=mcp-app",
        "_meta": {
            "ui": {
                "visibility": ["app"]
            }
        }
    })
}

fn sanitize_mirror_mime(mime_type: &str) -> Option<&'static str> {
    match mime_type.trim().to_ascii_lowercase().as_str() {
        "image/jpeg" => Some("image/jpeg"),
        "image/png" => Some("image/png"),
        "image/webp" => Some("image/webp"),
        _ => None,
    }
}

fn is_valid_strict_base64(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'='))
}

fn escape_html_text(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            other => out.push(other),
        }
    }
    out
}

/// Build the MCP `resources/read` response payload for `ui://agent-iphone/live-mirror`.
///
/// Strictly whitelists `mime_type` (`image/jpeg` | `image/png` | `image/webp`) and validates
/// `frame_base64` against `[A-Za-z0-9+/=]` to prevent HTML/XSS attribute injection in the
/// MCP Apps WebView sidebar, falling back to the placeholder on invalid input.
pub fn build_live_mirror_resource_read(
    lease: &FrameLease,
    frame_base64: Option<&str>,
    mime_type: &str,
) -> Value {
    let img_markup = match (sanitize_mirror_mime(mime_type), frame_base64) {
        (Some(safe_mime), Some(b64)) if is_valid_strict_base64(b64) => format!(
            "<img id=\"mirrorFrame\" src=\"data:{safe_mime};base64,{b64}\" alt=\"iPhone Live Mirror\" style=\"max-width:100%;border-radius:12px;\" />"
        ),
        _ => "<div id=\"mirrorPlaceholder\" style=\"padding:24px;color:#94a3b8;\">Waiting for frame…</div>".to_string(),
    };
    let safe_lease_id = escape_html_text(&lease.lease_id);
    let html = format!(
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\" />\
         <title>agent-iphone Live Mirror Sidebar</title></head>\
         <body style=\"margin:0;background:#0f1117;color:#eef2ff;font-family:-apple-system,sans-serif;padding:12px;\">\
         <div style=\"display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;font-size:12px;\">\
         <strong>agent-iphone Live Mirror</strong>\
         <span id=\"leaseBadge\">Lease: {lease_id} ({secs}s)</span></div>\
         {img_markup}\
         </body></html>",
        lease_id = safe_lease_id,
        secs = lease.duration.as_secs(),
    );

    serde_json::json!({
        "contents": [
            {
                "uri": LIVE_MIRROR_RESOURCE_URI,
                "mimeType": "text/html;profile=mcp-app",
                "text": html,
                "_meta": {
                    "ui": {
                        "visibility": ["app"]
                    },
                    "frameLease": lease.to_json()
                }
            }
        ]
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schemas::build_tool_definitions;

    #[test]
    fn workflow_registry_toggles_groups_and_preserves_manager_tool() {
        let all = build_tool_definitions(true);
        let reg = WorkflowRegistry::all_enabled();
        assert_eq!(reg.filter_definitions(&all).len(), all.len());

        // Disable vision & audio
        assert!(reg.disable(&[WorkflowGroup::Vision, WorkflowGroup::Audio]));
        let filtered = reg.filter_definitions(&all);
        assert!(!filtered.iter().any(|t| t.name == "phone_observe"));
        assert!(!filtered.iter().any(|t| t.name == "phone_audio"));
        assert!(filtered.iter().any(|t| t.name == "phone_manage_workflows"));

        // Even if set to empty, phone_manage_workflows remains enabled
        assert!(reg.set_enabled(&[]));
        let minimal = reg.filter_definitions(&all);
        assert_eq!(minimal.len(), 1);
        assert_eq!(minimal[0].name, "phone_manage_workflows");

        // Re-enable audio
        assert!(reg.enable(&[WorkflowGroup::Audio]));
        assert!(reg.is_tool_enabled("phone_audio"));
        assert!(!reg.enable(&[WorkflowGroup::Audio])); // idempotent
    }

    #[test]
    fn tools_list_changed_notification_has_spec_method() {
        let n = tools_list_changed_notification();
        assert_eq!(n["jsonrpc"], "2.0");
        assert_eq!(n["method"], "notifications/tools/list_changed");
    }

    #[test]
    fn frame_lease_expires_and_renews() {
        let mgr = FrameLeaseManager::new(Duration::from_millis(25));
        assert!(!mgr.is_leased());
        let lease = mgr.acquire_or_renew();
        assert!(lease.is_active());
        assert!(mgr.is_leased());

        let desc = live_mirror_resource_descriptor();
        assert_eq!(desc["uri"], LIVE_MIRROR_RESOURCE_URI);
        assert_eq!(
            desc["_meta"]["ui"]["visibility"],
            serde_json::json!(["app"])
        );

        let read = build_live_mirror_resource_read(&lease, Some("AAAA"), "image/jpeg");
        assert_eq!(
            read["contents"][0]["_meta"]["ui"]["visibility"],
            serde_json::json!(["app"])
        );
        assert!(
            read["contents"][0]["text"]
                .as_str()
                .unwrap()
                .contains("data:image/jpeg;base64,AAAA")
        );

        std::thread::sleep(Duration::from_millis(35));
        assert!(!mgr.is_leased());
        assert!(mgr.current_lease().is_none());
    }

    #[test]
    fn audit06_live_mirror_rejects_xss_mime_and_non_base64() {
        let mgr = FrameLeaseManager::new(Duration::from_secs(5));
        let lease = mgr.acquire_or_renew();

        // Malicious mime_type attempting attribute breakout -> falls back to placeholder
        let bad_mime = build_live_mirror_resource_read(
            &lease,
            Some("AAAA"),
            "image/jpeg\" onerror=\"alert(1)",
        );
        let html_mime = bad_mime["contents"][0]["text"].as_str().unwrap();
        assert!(!html_mime.contains("onerror"), "XSS leaked: {html_mime}");
        assert!(!html_mime.contains("<img"), "must fall back to placeholder");
        assert!(html_mime.contains("mirrorPlaceholder"));

        // Non-base64 payload attempting attribute breakout -> falls back to placeholder
        let bad_b64 =
            build_live_mirror_resource_read(&lease, Some("AAAA\" onload=\"alert(1)"), "image/png");
        let html_b64 = bad_b64["contents"][0]["text"].as_str().unwrap();
        assert!(!html_b64.contains("onload"), "XSS leaked: {html_b64}");
        assert!(!html_b64.contains("<img"), "must fall back to placeholder");
        assert!(html_b64.contains("mirrorPlaceholder"));

        // Valid whitelisted image/webp renders cleanly
        let ok = build_live_mirror_resource_read(&lease, Some("UklGRg=="), "image/webp");
        let html_ok = ok["contents"][0]["text"].as_str().unwrap();
        assert!(html_ok.contains("data:image/webp;base64,UklGRg=="));
    }

    #[test]
    fn poisoned_workflow_and_lease_mutexes_recover_without_panicking() {
        let reg = std::sync::Arc::new(WorkflowRegistry::all_enabled());
        let reg_clone = std::sync::Arc::clone(&reg);
        let _ = std::thread::spawn(move || {
            let _g = reg_clone.enabled.lock().unwrap();
            panic!("intentional workflow poison");
        })
        .join();
        assert!(reg.enabled.is_poisoned());
        assert!(!reg.enabled_groups().is_empty());

        let mgr = std::sync::Arc::new(FrameLeaseManager::new(Duration::from_secs(5)));
        let mgr_clone = std::sync::Arc::clone(&mgr);
        let _ = std::thread::spawn(move || {
            let _g = mgr_clone.current.lock().unwrap();
            panic!("intentional frame lease poison");
        })
        .join();
        assert!(mgr.current.is_poisoned());
        assert!(mgr.acquire_or_renew().is_active());
    }
}

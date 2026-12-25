//! Compile-time MCP tool input schemas (`serde` + `schemars`) for the `phone_*` tool suite.
//!
//! Matches `src/agent_iphone/mcp_server.py::build_tool_schemas` 1:1.

use std::collections::BTreeMap;

use schemars::{JsonSchema, schema_for};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

/// Environment variable selecting the default MCP tool surface profile
/// (`full`, `compact`, `code`, or `repl`).
pub const MCP_PROFILE_ENV: &str = "AGENT_IPHONE_MCP_PROFILE";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpToolDefinition {
    pub name: String,
    pub description: String,
    #[serde(rename = "inputSchema")]
    pub input_schema: Value,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct SessionOnlyParams {
    /// Private per-worker key when several workers share this MCP connection. Reuse on every call.
    pub session_key: Option<String>,
    /// Optional target device UDID/serial for multi-device concurrent fleet routing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udid: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct DevicesParams {
    /// Actively probe LAN multicast mDNS (`_apple-mobdev2._tcp.local.` and `_remotepairing._tcp.local.`) for Wi-Fi iOS devices.
    pub include_mdns: Option<bool>,
    /// Private per-worker key when several workers share this MCP connection. Reuse on every call.
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct ControlLockParams {
    /// Lock operation: `status` (default), `acquire`, `release`, or `wait`.
    pub operation: Option<String>,
    /// Legacy alias for `operation` (`status`, `acquire`, `release`, `wait`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action: Option<String>,
    /// Lease kind: `control` (default, exclusive writer) or `read` (shared non-blocking concurrent reader).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    /// Alias for `kind` (`read` or `control`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub access: Option<String>,
    pub owner: Option<String>,
    /// Required for `acquire` and `wait(auto_acquire=true)` (1-512 chars): describe the task so competing sessions know why the device is locked.
    pub reason: Option<String>,
    pub ttl: Option<u64>,
    pub auto_acquire: Option<bool>,
    pub timeout: Option<f64>,
    pub interval: Option<f64>,
    pub end_keep_awake: Option<bool>,
    pub session_key: Option<String>,
    /// Optional target device UDID/serial for multi-device concurrent fleet routing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udid: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct AppsParams {
    pub query: Option<String>,
    pub include_hidden: Option<bool>,
    pub include_internal: Option<bool>,
    pub session_key: Option<String>,
    /// Optional target device UDID/serial for multi-device concurrent fleet routing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udid: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct AxParams {
    pub max_elements: Option<usize>,
    pub timeout: Option<f64>,
    pub session_key: Option<String>,
    /// Optional target device UDID/serial for multi-device concurrent fleet routing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udid: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct PushParams {
    pub local_path: String,
    pub remote_path: String,
    pub domain: Option<String>,
    pub identifier: Option<String>,
    pub transport: Option<String>,
    pub session_key: Option<String>,
    /// Optional target device UDID/serial for multi-device concurrent fleet routing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udid: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct PullParams {
    pub remote_path: String,
    /// Destination local path for file download. Optional when `list_only=true`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_path: Option<String>,
    /// When `true`, list directory entries at `remote_path` (`house_arrest` / CoreDevice file service) without downloading.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub list_only: Option<bool>,
    pub overwrite: Option<bool>,
    pub domain: Option<String>,
    pub identifier: Option<String>,
    pub transport: Option<String>,
    pub session_key: Option<String>,
    /// Optional target device UDID/serial for multi-device concurrent fleet routing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udid: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct RegionParam {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct ObserveParams {
    /// Optional screenshot output filename/path (`.png` or `.jpg`) confined inside `<runtime_dir>/screenshots/`.
    pub output_path: Option<String>,
    /// Screen capture backend method: `auto` (default), `stream` (fast live HEVC stream frame decode when recording/streaming is active, with automatic fallback), `display_service`, `screenshot`, `simulator`, or `adb`.
    pub method: Option<String>,
    /// Element extraction mode: `auto` (default), `ax` (Accessibility tree), `hybrid` (AX + AetherUI/Omega vision + OCR), `vision` (AetherUI / AetherUI-Omega ONNX UI detector + OCR), `ocr` (OCR text only), or `none` (screenshot only).
    pub elements_mode: Option<String>,
    /// Optional OCR language hint (e.g. `en`, `ko`, `ja`).
    pub ocr_lang: Option<String>,
    /// Maximum image edge in pixels for the returned/saved screenshot (default: `1280`, capped at `1920` for MCP inline images).
    pub max_dim: Option<u32>,
    /// Optional crop region `{x, y, width, height}` in screenshot pixels.
    pub region: Option<RegionParam>,
    /// Overlay a coordinate grid on the captured screenshot.
    pub grid: Option<bool>,
    /// Coordinate grid spacing in pixels/points when `grid=true`.
    pub grid_step: Option<u32>,
    /// Overlay Cobalt `#3A5CFF` Set-of-Mark `@e1..@eN` badges on detected UI elements.
    pub som: Option<bool>,
    /// Include perceptual pixel diff score against the previous observation.
    pub include_diff: Option<bool>,
    /// Return element `bounds` and `center` in iOS logical points instead of pixels.
    pub point_coords: Option<bool>,
    /// Include a compact inline JPEG/PNG image block in the MCP response (default: `true`).
    pub include_image: Option<bool>,
    /// Inline image encoding format: `jpeg` (default) or `png`.
    pub image_format: Option<String>,
    /// JPEG compression quality (`1..=100`, default: `75`) when `image_format="jpeg"`.
    pub image_quality: Option<u8>,
    /// Wait for consecutive frames to visually settle before returning the observation.
    pub wait_stable: Option<bool>,
    /// Maximum wait duration in seconds when `wait_stable=true`.
    pub stable_timeout: Option<f64>,
    /// Required quiet settle window in seconds when `wait_stable=true`.
    pub stable_settle: Option<f64>,
    /// Frame polling interval in seconds when `wait_stable=true`.
    pub stable_poll_interval: Option<f64>,
    /// Perceptual diff threshold for stability when `wait_stable=true`.
    pub stable_threshold: Option<f64>,
    /// Private per-worker key when several workers share this MCP connection. Reuse on every call.
    pub session_key: Option<String>,
    /// Optional target device UDID/serial for multi-device concurrent fleet routing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udid: Option<String>,
    /// Output format for UI elements: `json` (default), `tree` (compact Aside indented AX-DSL), or `diff` (incremental +/-/~ diff).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    /// Case-insensitive substring filter over label/value/identifier/role/hint when `format` is `tree` or `diff`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query: Option<String>,
    /// Scope filter (`@eN` ref, identifier, or label) rooting the tree output at a matching subtree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
    /// Show only interactive controls (plus ancestor context) when `format` is `tree` or `diff`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interactive: Option<bool>,
    /// Maximum rendered tree depth when `format` is `tree` or `diff`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_depth: Option<usize>,
    /// AX-driven loading-indicator auto-settle budget in ms (`0..=4000`; 0ms overhead when idle).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_settle_ms: Option<u64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct ActParams {
    pub action: Option<String>,
    pub kind: Option<String>,
    pub selector: Option<Value>,
    #[serde(rename = "ref")]
    pub element_ref: Option<String>,
    pub label: Option<String>,
    pub labels: Option<Vec<String>>,
    pub exact: Option<bool>,
    pub max_elements: Option<usize>,
    pub ax_timeout: Option<f64>,
    pub identifier: Option<String>,
    pub role: Option<String>,
    pub observation_id: Option<String>,
    pub request_id: Option<String>,
    pub x: Option<f64>,
    pub y: Option<f64>,
    pub x2: Option<f64>,
    pub y2: Option<f64>,
    // Waypoints (`[[x,y],...]`) for `action="stroke"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub points: Option<Vec<Value>>,
    // Batched drawing timeline (polylines/taps/dots/sleeps, <=1024) for `action="strokes"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strokes: Option<Vec<Value>>,
    // W3C SVG path `d` string for `action="svg_path"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub svg_path: Option<String>,
    // Pause between strokes in ms (`0..=2000`, default 20).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gap_ms: Option<u64>,
    // Target bounding-box width for `action="svg_path"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<f64>,
    // Target bounding-box height for `action="svg_path"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<f64>,
    pub coord_space: Option<String>,
    pub text: Option<String>,
    pub type_method: Option<String>,
    pub clear: Option<bool>,
    pub submit: Option<bool>,
    pub bundle_id: Option<String>,
    pub kill_existing: Option<bool>,
    pub key: Option<String>,
    pub count: Option<usize>,
    pub button: Option<String>,
    pub direction: Option<String>,
    pub no_wait: Option<bool>,
    pub duration: Option<f64>,
    pub steps: Option<usize>,
    pub hold: Option<f64>,
    pub confirm_risky: Option<bool>,
    pub scale: Option<f64>,
    pub rotate_deg: Option<f64>,
    pub until: Option<Value>,
    pub max_steps: Option<usize>,
    pub arguments: Option<Vec<String>>,
    pub environment: Option<BTreeMap<String, String>>,
    pub banner_guard: Option<bool>,
    pub banner_wait_timeout: Option<f64>,
    pub call_guard: Option<bool>,
    pub observe_after: Option<bool>,
    pub observe_delay: Option<f64>,
    pub observe_output_path: Option<String>,
    pub observe_elements: Option<String>,
    pub observe_max_dim: Option<u32>,
    pub grid: Option<bool>,
    pub grid_step: Option<u32>,
    pub som: Option<bool>,
    pub wait_stable: Option<bool>,
    pub stable_timeout: Option<f64>,
    pub stable_settle: Option<f64>,
    pub stable_poll_interval: Option<f64>,
    pub stable_threshold: Option<f64>,
    pub point_coords: Option<bool>,
    pub include_image: Option<bool>,
    pub image_format: Option<String>,
    pub image_quality: Option<u8>,
    pub session_key: Option<String>,
    /// Single-use human ApprovalCard ID for risky actions.
    pub approval_card_id: Option<String>,
    // Target normalized ratio (`0.0..=1.0`) for `action="slider"`.
    pub target_ratio: Option<f64>,
    // Target URL/deep-link for `action="open_url"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uri: Option<String>,
    // Local `.ipa`/`.app`/`.apk` path for `action="install_app"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_path: Option<String>,
    // Upgrade existing installation on `install_app` (default `true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upgrade: Option<bool>,
    // Simulated GPS latitude (`-90..=90`) for `set_location`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latitude: Option<f64>,
    // Simulated GPS longitude (`-180..=180`) for `set_location`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub longitude: Option<f64>,
    // UI appearance (`light`|`dark`) for `set_appearance`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub appearance: Option<String>,
    // BCP-47 locale override (e.g. `en_US`) for `launch_app`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub locale: Option<String>,
    // Native AX action for `ax_action`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ax_action: Option<String>,
    // Preferred alert button (`cancel`|`accept`|label) for `handle_alert`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefer: Option<String>,
    // Local PNG/JPEG file path for `clipboard_set`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_path: Option<String>,
    // Target device UDID/serial for fleet routing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udid: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct BatchParams {
    /// Ordered steps. Each step is a `PhoneAction` (`action`/`kind`, e.g. `tap`, `type`, `launch`),
    /// or a declarative flow step:
    /// - `{"action":"sleep","seconds":1}`
    /// - `{"action":"observe","som":true}`
    /// - `{"action":"read_list","store":"rows","role":"button"}` → ordered `@eN` refs; later steps can
    ///   interpolate `{{rows.elements.0.label}}` or `{{rows.element_count}}`
    /// - `{"action":"assert","label":"Wi-Fi","timeout":5}` → fails the step with `ASSERT_FAILED`
    /// - `{"action":"when","label":"Wi-Fi","then":[...],"else":[...]}` → conditional branch
    ///   (`ref`/`element_ref`, `text`, `identifier`, `role`, `gone_label`, `gone_text`, `count_gte` also work)
    #[serde(default)]
    pub steps: Vec<Map<String, Value>>,
    /// Optional declarative Maestro-compatible YAML or JSON flow string executed sequentially via `FlowRunner`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flow_yaml: Option<String>,
    /// Optional recorded `MacroRecording` JSON object replayed deterministically via `MacroReplayer` with LLM divergence handoff.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub macro_recording: Option<Value>,
    /// When `true`, run bounded autonomous BFS UI exploration (`explore_ui`) with risky-element filtering.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub explore: Option<bool>,
    /// Maximum exploration steps when `explore=true` (default: `20`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_steps: Option<usize>,
    /// Maximum BFS navigation depth when `explore=true` (default: `4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_depth: Option<usize>,
    /// Optional app bundle ID confining autonomous UI exploration when `explore=true`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle_id: Option<String>,
    /// Optional natural-language goal for the autonomous multimodal VLM sub-agent pilot (`VlmPilot`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pilot_goal: Option<String>,
    /// Multimodal VLM wire protocol provider (`"openai"` or `"anthropic"`) when `pilot_goal` is set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pilot_provider: Option<String>,
    /// Optional VLM API base URL override when `pilot_goal` is set (defaults to `https://api.openai.com/v1` or `https://api.anthropic.com`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pilot_base_url: Option<String>,
    /// Optional VLM model identifier when `pilot_goal` is set (default: `"gpt-4o"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pilot_model: Option<String>,
    /// Opaque `SecretHandle` URI for the VLM API key (e.g. `env://OPENAI_API_KEY`); never pass a raw secret.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pilot_api_key_handle: Option<String>,
    /// Optional maximum wall-clock duration in seconds for `pilot_goal` execution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_duration_secs: Option<f64>,
    /// Optional confirmation flag for risky steps when executing `flow_yaml` or `pilot_goal`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confirm_risky: Option<bool>,
    pub args: Option<Map<String, Value>>,
    pub stop_on_error: Option<bool>,
    /// Capture a final screen observation after all steps finish. If this post-batch observation fails after steps executed, the response preserves executed `results` alongside `observe_after_error` (with `ok: false`).
    pub observe_after: Option<bool>,
    pub observe_elements: Option<String>,
    pub som: Option<bool>,
    pub point_coords: Option<bool>,
    pub include_image: Option<bool>,
    pub image_format: Option<String>,
    pub image_quality: Option<u8>,
    /// Append a lightweight AX element list (`elements_at_end`) after the flow completes.
    pub list_elements_at_end: Option<bool>,
    pub session_key: Option<String>,
    /// Optional target device UDID/serial for multi-device concurrent fleet routing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udid: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct PauseParams {
    pub reason: Option<String>,
    pub session_key: Option<String>,
    /// Optional target device UDID/serial for multi-device concurrent fleet routing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udid: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct WaitParams {
    pub text: Option<String>,
    pub label: Option<String>,
    pub identifier: Option<String>,
    pub gone_text: Option<String>,
    pub screen_changed: Option<bool>,
    pub since_observation_id: Option<String>,
    pub timeout: Option<f64>,
    pub interval: Option<f64>,
    pub method: Option<String>,
    pub ocr_lang: Option<String>,
    pub max_dim: Option<u32>,
    pub point_coords: Option<bool>,
    pub include_image: Option<bool>,
    pub image_format: Option<String>,
    pub image_quality: Option<u8>,
    pub session_key: Option<String>,
    /// Optional target device UDID/serial for multi-device concurrent fleet routing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udid: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct WaitAuthParams {
    pub timeout: Option<f64>,
    pub interval: Option<f64>,
    pub threshold: Option<f64>,
    pub settle: Option<f64>,
    pub settle_threshold: Option<f64>,
    pub ignore_top_ratio: Option<f64>,
    pub pixel_delta: Option<u8>,
    pub output_path: Option<String>,
    pub method: Option<String>,
    pub max_dim: Option<u32>,
    pub capture_timeout: Option<f64>,
    pub until_unlocked: Option<bool>,
    pub settle_delay: Option<f64>,
    pub point_coords: Option<bool>,
    pub include_image: Option<bool>,
    pub image_format: Option<String>,
    pub image_quality: Option<u8>,
    pub session_key: Option<String>,
    /// Optional target device UDID/serial for multi-device concurrent fleet routing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udid: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct WaitReadyParams {
    pub timeout: Option<f64>,
    pub interval: Option<f64>,
    pub wait_lock: Option<bool>,
    pub wait_unlocked: Option<bool>,
    pub wait_unpaused: Option<bool>,
    pub gone_bundle_id: Option<String>,
    pub gone_bundle_ids: Option<Vec<String>>,
    pub gone_app: Option<String>,
    pub gone_apps: Option<Vec<String>>,
    pub auto_acquire: Option<bool>,
    pub owner: Option<String>,
    /// Required for `acquire` and `wait(auto_acquire=true)` (1-512 chars): describe the task so competing sessions know why the device is locked.
    pub reason: Option<String>,
    pub ttl: Option<u64>,
    pub session_key: Option<String>,
    /// Optional target device UDID/serial for multi-device concurrent fleet routing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udid: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct DoctorParams {
    pub reset_stream: Option<bool>,
    pub device_checks: Option<bool>,
    pub fix_wifi: Option<bool>,
    pub touch_test: Option<bool>,
    /// Query mounted Cryptexes and automatically resolve/download/install a Cryptex DeveloperDiskImage (uses `ddi_dir` when provided, or zero-config auto-fetch when omitted; requires `--allow-control`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub install_ddi: Option<bool>,
    /// Optional local restore directory containing a Cryptex1 DeveloperDiskImage bundle to install when `install_ddi=true` (omit for zero-config auto-resolution/download).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ddi_dir: Option<String>,
    pub session_key: Option<String>,
    /// Optional target device UDID/serial for multi-device concurrent fleet routing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udid: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct ReadParams {
    pub app_only: Option<bool>,
    pub include_offscreen: Option<bool>,
    pub full: Option<bool>,
    pub raw: Option<bool>,
    pub max_age_ms: Option<u64>,
    /// Optional fallback when RemoteAX is unavailable (`"vision"`, `"auto"`, or `"ocr"`): captures a screenshot and returns Vision/OCR elements in the same schema.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback: Option<String>,
    /// Output format: `json` (default), `tree` (compact Aside indented AX-DSL), or `diff` (incremental +/-/~ diff preserving stable `@eN` refs).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    /// Case-insensitive substring filter over label/value/identifier/role/hint (preserves active `@eN` IDs).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query: Option<String>,
    /// Scope filter (`@eN` ref, identifier, or label) rooting the rendered tree at the matching subtree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
    /// Restrict rendered nodes to interactive controls (plus ancestor context).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interactive: Option<bool>,
    /// Maximum rendered tree depth.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_depth: Option<usize>,
    /// Maximum output characters before 80/20 head-tail truncation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_chars: Option<usize>,
    /// Append `@[x,y,w,h]` bounds annotations to rendered DSL lines.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include_bounds: Option<bool>,
    /// AX-driven loading-indicator auto-settle budget in ms (`0..=4000`; 0ms overhead when idle).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_settle_ms: Option<u64>,
    pub session_key: Option<String>,
    /// Optional target device UDID/serial for multi-device concurrent fleet routing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udid: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct FindParams {
    pub selector: Value,
    pub include_offscreen: Option<bool>,
    pub limit: Option<usize>,
    pub session_key: Option<String>,
    /// Optional target device UDID/serial for multi-device concurrent fleet routing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udid: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct SyslogParams {
    pub action: String,
    pub apps: Option<Vec<String>>,
    pub processes: Option<Vec<String>>,
    pub pid: Option<u32>,
    pub level: Option<String>,
    pub after: Option<u64>,
    pub grep: Option<String>,
    pub max: Option<usize>,
    pub output_path: Option<String>,
    pub max_mb: Option<usize>,
    pub buffer_entries: Option<usize>,
    pub buffer_mb: Option<usize>,
    pub session_key: Option<String>,
    /// Optional target device UDID/serial for multi-device concurrent fleet routing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udid: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct RecordParams {
    pub action: String,
    pub output_path: Option<String>,
    pub display_id: Option<u32>,
    pub max_seconds: Option<f64>,
    pub rotation: Option<u16>,
    pub session_key: Option<String>,
    /// Optional target device UDID/serial for multi-device concurrent fleet routing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udid: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct ScriptParams {
    pub code: Option<String>,
    pub script: Option<String>,
    pub name: Option<String>,
    pub list_only: Option<bool>,
    pub show: Option<String>,
    pub args: Option<Map<String, Value>>,
    pub timeout_s: Option<f64>,
    pub memory_mb: Option<usize>,
    pub session_key: Option<String>,
    /// Optional target device UDID/serial for multi-device concurrent fleet routing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udid: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct DndParams {
    /// Operation: `"status"` reports Focus/DND availability honestly (`supported: false, applied_to_device: false`); mutating actions (`"on"`, `"off"`, `"toggle"`) fail closed with `DND_DEVICE_UNSUPPORTED` because iOS CoreDevice exposes no Focus/DND mutation service.
    pub action: String,
    pub focus: Option<String>,
    pub control: Option<String>,
    pub session_key: Option<String>,
    /// Optional target device UDID/serial for multi-device concurrent fleet routing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udid: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct ConnectParams {
    pub action: Option<String>,
    pub ip: Option<String>,
    /// Optional Tailscale WAN CGNAT (`100.64.0.0/10`) or IPv6 ULA (`fd7a:115c:a1e0::/48`) target IP.
    pub tailnet_ip: Option<String>,
    pub udid: Option<String>,
    pub port: Option<u16>,
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct DiagnoseParams {
    pub wifi: Option<bool>,
    pub duration_s: Option<u64>,
    /// Optional target device UDID/serial for multi-device concurrent fleet routing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udid: Option<String>,
    pub output_path: Option<String>,
    /// Optional network packet capture duration in seconds via `pcapd` (e.g. `5.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capture_traffic_secs: Option<f64>,
    /// Maximum packets to capture when `capture_traffic_secs` is set (default: `500`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_packets: Option<usize>,
    /// Optional `.pcap` output path confined inside the private runtime directory when `capture_traffic_secs` is set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pcap_output_path: Option<String>,
    /// Optional process name filter when `capture_traffic_secs` is set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub process_filter: Option<String>,
    /// Optional read-only WebView inspection mode: `"list"`, `"dom"`, `"console"`, or `"network"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub webview_mode: Option<String>,
    /// Optional CSS selector / query arg for `webview_mode="dom"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub webview_arg: Option<String>,
    /// Optional collection window in milliseconds for `webview_mode="console"|"network"` (default: `1500`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub webview_collect_ms: Option<u64>,
    /// Optional remote file domain for directory listing (`"app_data"`, `"temporary"`, `"system_crash_logs"`, etc.).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub list_files_domain: Option<String>,
    /// Optional remote directory path to list (e.g. `"/"` or `"/Documents"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub list_files_path: Option<String>,
    /// Optional target app bundle ID (used for `list_files` house_arrest or `webview_mode`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle_id: Option<String>,
    /// When `true`, include bounded screen transition history and loop diagnosis from `ScreenHistory`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include_screen_history: Option<bool>,
    /// When `true`, include structured Dynamic Island and Lock Screen Live Activity cards (`C3.6`, read-only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include_live_activities: Option<bool>,
    /// Optional Wi-Fi HTTP/HTTPS MITM proxy action: `"start"`, `"stop"`, `"status"`, `"exchanges"`, or `"export_ca"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mitm_action: Option<String>,
    /// Optional listen socket address for `mitm_action="start"` (e.g. `"127.0.0.1:8899"` or `"127.0.0.1:0"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mitm_listen: Option<String>,
    /// Optional export directory (confined inside the private runtime directory) for MITM Root CA `.pem`/`.mobileconfig` artifacts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mitm_export_dir: Option<String>,
    /// When `true`, clear buffered MITM exchanges after returning them (`mitm_action="status"|"exchanges"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mitm_clear: Option<bool>,
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct CrashesParams {
    /// Optional case-insensitive substring matching process or crash filename.
    pub process: Option<String>,
    /// Maximum number of crash report entries to return.
    pub limit: Option<usize>,
    /// Whether to include archived crash reports under `Retired/`.
    pub include_retired: Option<bool>,
    pub session_key: Option<String>,
    /// Optional target device UDID/serial for multi-device concurrent fleet routing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udid: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct FillSecretParams {
    /// Opaque secret handle URI (e.g. `env://MY_PIN`, `vault://op/item`, `keychain://svc/acct`). Never pass raw secret text.
    pub handle: String,
    pub clear: Option<bool>,
    pub submit: Option<bool>,
    pub type_method: Option<String>,
    pub session_key: Option<String>,
    /// Optional single-use out-of-band human `ApprovalCard` ID when `--require-human-approval` is active.
    pub approval_card_id: Option<String>,
    /// Optional target device UDID/serial for multi-device concurrent fleet routing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udid: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct ManageWorkflowsParams {
    /// Operation: `list` (default), `enable`, `disable`, or `set`.
    pub action: Option<String>,
    /// Workflow group names: `core`, `input`, `vision`, `safety`, `diagnostics`, `audio`.
    pub workflows: Option<Vec<String>>,
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct AudioParams {
    /// Operation: `transcribe` (default when `audio_path` is provided), `check_silence`, `capture`, `capture_and_transcribe`, or `status`.
    pub action: Option<String>,
    /// Path to a local 16-bit PCM WAV file inside the private runtime directory to gate and transcribe.
    pub audio_path: Option<String>,
    /// Capture duration in seconds (`0.1..=60.0`, default: `5.0`) when `action` is `capture` or `capture_and_transcribe`.
    pub duration_secs: Option<f64>,
    /// Optional output WAV filename/path confined inside the private runtime directory for `capture` / `capture_and_transcribe`.
    pub output_path: Option<String>,
    /// RMS silence gate threshold in dBFS (default: `-50.0`).
    pub silence_gate_db: Option<f64>,
    /// Optional ISO language code passed to `whisper.cpp` (e.g. `en`, `ko`).
    pub language: Option<String>,
    pub session_key: Option<String>,
    /// Optional target device UDID/serial for multi-device concurrent fleet routing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udid: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct CanvasParams {
    /// Operation: `observe` (default), `act`, or `status`.
    pub op: Option<String>,
    /// Target devices (`[alias=][platform:]device_id`, e.g. `iphone=ios:00008140-AAAA`, `android:emulator-5554`).
    pub devices: Option<Vec<String>>,
    /// Auto-tiling layout mode (`auto`, `horizontal`, `vertical`, `grid`).
    pub layout: Option<String>,
    /// Explicit column count when `layout="grid"`.
    pub columns: Option<u32>,
    /// Maximum edge in pixels per device tile (default: 720).
    pub tile_max_dim: Option<u32>,
    /// Per-device timeout in milliseconds for failure isolation (default: 10000).
    pub per_device_timeout_ms: Option<u64>,
    /// Maximum concurrent device tasks (default: 4).
    pub max_concurrency: Option<usize>,
    /// Optional output PNG filename confined inside `<runtime_dir>/canvas/`.
    pub output_path: Option<String>,
    /// Include inline composite image block (default: `true` for observe).
    pub include_image: Option<bool>,
    /// Element extraction mode per tile (`auto`, `ax`, `hybrid`, `vision`, `ocr`, `none`).
    pub elements_mode: Option<String>,
    /// Overlay Set-of-Mark badges on per-tile observations.
    pub som: Option<bool>,
    /// Overlay coordinate grid on per-tile observations.
    pub grid: Option<bool>,
    /// Targeted multi-device actions when `op="act"` (each item accepts `action`, `target`, namespaced `ref` like `iphone:e1`, `x`, `y`, `text`, `key`, `direction`, `request_id`).
    #[serde(default)]
    pub actions: Vec<Map<String, Value>>,
    /// Capture a fresh multi-device canvas observation after `op="act"`.
    pub observe_after: Option<bool>,
    /// Include `lucy-vd/canvas-event/v1` spatial canvas events in the response.
    pub include_lucy_vd_events: Option<bool>,
    pub session_key: Option<String>,
    /// Optional single-device UDID shorthand when `devices` is omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udid: Option<String>,
}

/// Tool surface profile:
/// - `Full` (30 tools): complete per-capability MCP catalog
/// - `Compact` (5 tools): multiplexed `phone_describe`/`phone_observe`/`phone_act`/`phone_eval`/`phone_control`
/// - `Code` (2 tools): persistent sticky QuickJS `phone_repl` + `phone_help`
/// - `Repl` (1 tool): ultra-minimal persistent sticky QuickJS `phone_repl` with built-in `phone.help()`/`phone.appGuide()`
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolProfile {
    #[default]
    Full,
    Compact,
    Code,
    Repl,
}

impl ToolProfile {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "full" | "default" => Ok(Self::Full),
            "compact" | "5" | "minimal" => Ok(Self::Compact),
            "code" | "2" | "codemode" | "code_mode" => Ok(Self::Code),
            "repl" | "1" | "single" => Ok(Self::Repl),
            other => Err(format!(
                "Unsupported tool profile {other:?}; expected 'full', 'compact', 'code', or 'repl'"
            )),
        }
    }

    pub fn from_env() -> Option<Self> {
        std::env::var(MCP_PROFILE_ENV)
            .ok()
            .and_then(|v| Self::parse(&v).ok())
    }

    pub fn from_env_or(default: Self) -> Self {
        Self::from_env().unwrap_or(default)
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Compact => "compact",
            Self::Code => "code",
            Self::Repl => "repl",
        }
    }
}

/// Parameters for `phone_repl` (persistent sticky QuickJS session in `--profile code` / `--profile repl`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct ReplParams {
    /// Synchronous JavaScript snippet to evaluate in the persistent QuickJS VM (`phone.*` API; `var`/`globalThis` state persists across calls until reset/TTL/taint wipe).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    /// Wipe and reset the persistent QuickJS VM before evaluating `code` (or alone when `code` is omitted).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reset: Option<bool>,
    /// Return persistent REPL status (generation, memory limit, idle TTL, wipe reason, taint/yield state) without executing `code`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<bool>,
    /// Per-call execution timeout in seconds (0.1..=120.0; default 30.0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_s: Option<f64>,
    /// Private per-worker key isolating sticky REPL VMs and leases when workers share this MCP connection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_key: Option<String>,
    /// Optional target device UDID/serial for multi-device concurrent fleet routing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udid: Option<String>,
}

/// Parameters for `phone_help` (runtime QuickJS API reference & lazy iOS app micro-guide lookup in `--profile code`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct HelpParams {
    /// Help topic (`overview`, `read`, `act`, `observe`, `repl`, `guides`, `safety`) or app name/bundle when `kind="app_guide"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub topic: Option<String>,
    /// Help mode: `api` (default QuickJS `phone.*` reference), `app_guide` (lazy <400-char iOS app micro-guide), or `list_apps` (available guides).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    /// App bundle ID or display name (e.g. `com.apple.Preferences` or `Settings`) for lazy micro-guide lookup.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub app: Option<String>,
    /// Force returning the full micro-guide even if already returned in this session.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub force: Option<bool>,
    /// Private per-worker key for per-session lazy `appGuide` tracking.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_key: Option<String>,
    /// Optional target device UDID/serial for multi-device concurrent fleet routing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udid: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct CompactDescribeParams {
    /// Read-only inspection operation: `devices`, `capabilities`, `status`, `apps`, `icons`, `ax`, `read`, `find`, `crashes`, `doctor`, `diagnose`, `syslog`, `webview`, `files`, `ls`, `traffic`, `history`, `appearance`, `location_scenarios`, `live_activities`, `clipboard`, `alert`, `mitm` (read-only status/exchanges).
    pub op: String,
    /// Optional operation-specific parameters object.
    pub params: Option<Map<String, Value>>,
    pub session_key: Option<String>,
    /// Optional target device UDID/serial for multi-device concurrent fleet routing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udid: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct CompactControlParams {
    /// Control/lifecycle operation: `lock`, `pause`, `wait`, `wait_auth`, `wait_ready`, `connect`, `record`, `estop`, `flow`, `explore`, `pilot`, `mitm` (`start`/`stop`/`status`/`exchanges`/`export_ca`).
    pub op: String,
    /// Optional operation-specific parameters object.
    pub params: Option<Map<String, Value>>,
    pub session_key: Option<String>,
    /// Optional target device UDID/serial for multi-device concurrent fleet routing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udid: Option<String>,
}

/// Extended `phone_act` schema for `--profile compact` supporting multiplexed `batch`,
/// `fill_secret`, `push`, `pull`, and `dnd` actions alongside standard HID/app actions.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct CompactActParams {
    pub action: Option<String>,
    pub kind: Option<String>,
    pub selector: Option<Value>,
    #[serde(rename = "ref")]
    pub element_ref: Option<String>,
    pub label: Option<String>,
    pub labels: Option<Vec<String>>,
    pub exact: Option<bool>,
    pub max_elements: Option<usize>,
    pub ax_timeout: Option<f64>,
    pub identifier: Option<String>,
    pub role: Option<String>,
    pub observation_id: Option<String>,
    pub request_id: Option<String>,
    pub x: Option<f64>,
    pub y: Option<f64>,
    pub x2: Option<f64>,
    pub y2: Option<f64>,
    // Waypoints (`[[x,y],...]`) for `action="stroke"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub points: Option<Vec<Value>>,
    // Batched drawing timeline (polylines/taps/dots/sleeps, <=1024) for `action="strokes"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strokes: Option<Vec<Value>>,
    // W3C SVG path `d` string for `action="svg_path"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub svg_path: Option<String>,
    // Pause between strokes in ms (`0..=2000`, default 20).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gap_ms: Option<u64>,
    // Target bounding-box width for `action="svg_path"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<f64>,
    // Target bounding-box height for `action="svg_path"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<f64>,
    pub coord_space: Option<String>,
    pub text: Option<String>,
    pub type_method: Option<String>,
    pub clear: Option<bool>,
    pub submit: Option<bool>,
    pub bundle_id: Option<String>,
    pub kill_existing: Option<bool>,
    pub key: Option<String>,
    pub count: Option<usize>,
    pub button: Option<String>,
    pub direction: Option<String>,
    pub no_wait: Option<bool>,
    pub duration: Option<f64>,
    // Ordered step objects array for `action="batch"`, or interpolation step count for swipe/drag.
    pub steps: Option<Value>,
    pub hold: Option<f64>,
    pub confirm_risky: Option<bool>,
    pub scale: Option<f64>,
    pub rotate_deg: Option<f64>,
    pub until: Option<Value>,
    pub max_steps: Option<usize>,
    pub arguments: Option<Vec<String>>,
    pub environment: Option<BTreeMap<String, String>>,
    pub banner_guard: Option<bool>,
    pub banner_wait_timeout: Option<f64>,
    pub call_guard: Option<bool>,
    pub observe_after: Option<bool>,
    pub observe_delay: Option<f64>,
    pub observe_output_path: Option<String>,
    pub observe_elements: Option<String>,
    pub observe_max_dim: Option<u32>,
    pub grid: Option<bool>,
    pub grid_step: Option<u32>,
    pub som: Option<bool>,
    pub wait_stable: Option<bool>,
    pub stable_timeout: Option<f64>,
    pub stable_settle: Option<f64>,
    pub stable_poll_interval: Option<f64>,
    pub stable_threshold: Option<f64>,
    pub point_coords: Option<bool>,
    pub include_image: Option<bool>,
    pub image_format: Option<String>,
    pub image_quality: Option<u8>,
    pub session_key: Option<String>,
    // Single-use human ApprovalCard ID for risky actions.
    pub approval_card_id: Option<String>,
    // Target normalized ratio (`0.0..=1.0`) for `action="slider"`.
    pub target_ratio: Option<f64>,
    // Target URL/deep-link for `action="open_url"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uri: Option<String>,
    // Local path for `install_app`, `push`, or `pull`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_path: Option<String>,
    // Upgrade existing app on `install_app` (default `true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upgrade: Option<bool>,
    // GPS latitude (`-90..=90`) for `set_location`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latitude: Option<f64>,
    // GPS longitude (`-180..=180`) for `set_location`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub longitude: Option<f64>,
    // UI appearance (`light`|`dark`) for `set_appearance`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub appearance: Option<String>,
    // BCP-47 locale override (e.g. `en_US`) for `launch_app`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub locale: Option<String>,
    // Native AX action for `ax_action`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ax_action: Option<String>,
    // Preferred alert button (`cancel`|`accept`|label) for `handle_alert`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefer: Option<String>,
    // Local PNG/JPEG path for `clipboard_set`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_path: Option<String>,
    /// Secret handle URI (e.g. env://MY_PIN) for fill_secret.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub handle: Option<String>,
    // Remote file path for `push` or `pull`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote_path: Option<String>,
    // CoreDevice file domain for `push` or `pull`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub domain: Option<String>,
    // File transport (`coredevice`|`afc`) for `push` or `pull`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transport: Option<String>,
    // Overwrite local file on `pull`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overwrite: Option<bool>,
    // List remote directory entries without downloading on `pull`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub list_only: Option<bool>,
    // DND sub-op (`status`|`on`|`off`|`toggle`) for `dnd`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dnd_action: Option<String>,
    // Focus mode name for `dnd`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focus: Option<String>,
    // Focus control name for `dnd`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub control: Option<String>,
    // Template args map for `batch`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub args: Option<Map<String, Value>>,
    // Stop batch on first error (default `true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_on_error: Option<bool>,
    // Maestro YAML/JSON flow string for `batch`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flow_yaml: Option<String>,
    // `MacroRecording` JSON object for `batch`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub macro_recording: Option<Value>,
    // Append AX element list after `batch`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub list_elements_at_end: Option<bool>,
    // Target device UDID/serial for fleet routing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udid: Option<String>,
}

/// Unwrap `schemars`'s `Option<T>` nullability (`["T", "null"]` or `anyOf: [T, {"type": "null"}]`)
/// on optional Rust struct fields into honest **optional non-nullable** `T` in the semantic
/// source contract, so `StrictMcp` stays clean and `OpenAiStrict` can compile optional fields
/// reversibly with the null-sentinel transform.
fn unwrap_optional_non_nullable(node: &mut Value) {
    let Some(obj) = node.as_object_mut() else {
        return;
    };
    if let Some(Value::Array(types)) = obj.get("type").cloned() {
        let non_null: Vec<Value> = types
            .into_iter()
            .filter(|t| t.as_str() != Some("null"))
            .collect();
        if non_null.len() == 1 {
            obj.insert("type".to_owned(), non_null[0].clone());
        } else if !non_null.is_empty() {
            obj.insert("type".to_owned(), Value::Array(non_null));
        }
        return;
    }
    if let Some(Value::Array(variants)) = obj.get("anyOf").cloned() {
        let non_null: Vec<Value> = variants
            .into_iter()
            .filter(|v| {
                v.as_object()
                    .and_then(|o| o.get("type"))
                    .and_then(Value::as_str)
                    != Some("null")
            })
            .collect();
        if non_null.len() == 1 {
            let desc = obj.get("description").cloned();
            let mut single = non_null[0].clone();
            if let (Some(d), Some(s_obj)) = (desc, single.as_object_mut()) {
                s_obj.entry("description".to_owned()).or_insert(d);
            }
            *node = single;
        }
    }
}

/// Rust `schemars` numeric format hints that are not standard JSON Schema formats.
pub(crate) const RUST_NUMERIC_FORMATS: &[&str] = &[
    "uint", "uint8", "uint16", "uint32", "uint64", "usize", "int", "int8", "int16", "int32",
    "int64", "isize", "double", "float",
];

/// Preserve canonical JSON Schema (`format`, `additionalProperties`, honest `required` &
/// explicit nullability) while inlining local `#/definitions/` references (preserving
/// referring `description`), stripping non-standard Rust `schemars` numeric format hints,
/// closing struct objects with `additionalProperties: false`,
/// and ensuring boolean schemas / array items always carry concrete object types.
fn inline_canonical_schema_node(node: &mut Value, defs: &Map<String, Value>, depth: usize) {
    if depth > 32 {
        return;
    }
    if node.is_boolean() {
        *node = serde_json::json!({ "type": "object" });
        return;
    }

    if let Some(ref_key) = node
        .as_object()
        .and_then(|o| o.get("$ref"))
        .and_then(Value::as_str)
        .and_then(|s| {
            s.strip_prefix("#/definitions/")
                .or_else(|| s.strip_prefix("#/$defs/"))
        })
        .map(ToString::to_string)
    {
        if let Some(target) = defs.get(&ref_key) {
            let desc = node.as_object().and_then(|o| o.get("description")).cloned();
            let mut inlined = target.clone();
            inline_canonical_schema_node(&mut inlined, defs, depth + 1);
            if let (Some(d), Some(obj)) = (desc, inlined.as_object_mut()) {
                obj.entry("description".to_string()).or_insert(d);
            }
            *node = inlined;
            return;
        }
    }

    let Some(obj) = node.as_object_mut() else {
        return;
    };

    if let Some(fmt) = obj.get("format").and_then(Value::as_str)
        && RUST_NUMERIC_FORMATS.contains(&fmt)
    {
        obj.remove("format");
    }

    for combiner in ["anyOf", "oneOf", "allOf"] {
        if let Some(arr) = obj.get_mut(combiner).and_then(Value::as_array_mut) {
            for item in arr.iter_mut() {
                inline_canonical_schema_node(item, defs, depth + 1);
            }
        }
    }

    // Collect required property names so optional fields unwrap `Option<T>` cleanly.
    let required_names: std::collections::BTreeSet<String> = obj
        .get("required")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(ToOwned::to_owned)
                .collect()
        })
        .unwrap_or_default();

    if let Some(props) = obj.get_mut("properties").and_then(Value::as_object_mut) {
        for (k, v) in props.iter_mut() {
            inline_canonical_schema_node(v, defs, depth + 1);
            if !required_names.contains(k) {
                unwrap_optional_non_nullable(v);
            }
        }
        // Close struct objects explicitly unless intentionally declared as an open map.
        if obj.get("type").and_then(Value::as_str) == Some("object") {
            obj.entry("additionalProperties".to_owned())
                .or_insert(Value::Bool(false));
        }
    }

    if let Some(items) = obj.get_mut("items") {
        inline_canonical_schema_node(items, defs, depth + 1);
    }

    if let Some(addl) = obj.get_mut("additionalProperties") {
        if addl.is_object() {
            inline_canonical_schema_node(addl, defs, depth + 1);
        }
    }

    // Ensure every array schema has a concrete object `items` with a string `type`.
    if obj.get("type").and_then(Value::as_str) == Some("array") {
        let needs_items = match obj.get("items") {
            Some(Value::Object(m)) => !m.get("type").is_some_and(Value::is_string),
            _ => true,
        };
        if needs_items {
            obj.insert("items".into(), serde_json::json!({ "type": "object" }));
        }
    }
}

fn schema_json<T: JsonSchema>() -> Value {
    let mut val = serde_json::to_value(schema_for!(T)).unwrap_or_else(|_| serde_json::json!({}));
    let mut defs = Map::new();
    if let Some(obj) = val.as_object_mut() {
        for key in ["definitions", "$defs"] {
            if let Some(Value::Object(m)) = obj.remove(key) {
                for (k, v) in m {
                    defs.insert(k, v);
                }
            }
        }
        obj.remove("$schema");
        obj.remove("title");
    }
    inline_canonical_schema_node(&mut val, &defs, 0);
    if let Some(obj) = val.as_object_mut()
        && obj.get("type").and_then(Value::as_str) == Some("object")
    {
        obj.entry("additionalProperties".to_owned())
            .or_insert(Value::Bool(false));
    }
    crate::schema_compat::canonicalize_json(&val)
}

fn set_prop_enum(schema: &mut Value, prop: &str, values: &[&str]) {
    if let Some(prop_obj) = schema
        .get_mut("properties")
        .and_then(Value::as_object_mut)
        .and_then(|p| p.get_mut(prop))
        .and_then(Value::as_object_mut)
    {
        prop_obj.insert(
            "enum".to_owned(),
            Value::Array(
                values
                    .iter()
                    .map(|s| Value::String((*s).to_owned()))
                    .collect(),
            ),
        );
    }
}

fn set_prop_bounds(schema: &mut Value, prop: &str, min: Option<Value>, max: Option<Value>) {
    if let Some(prop_obj) = schema
        .get_mut("properties")
        .and_then(Value::as_object_mut)
        .and_then(|p| p.get_mut(prop))
        .and_then(Value::as_object_mut)
    {
        if let Some(mn) = min {
            prop_obj.insert("minimum".to_owned(), mn);
        }
        if let Some(mx) = max {
            prop_obj.insert("maximum".to_owned(), mx);
        }
    }
}

fn set_prop_schema(schema: &mut Value, prop: &str, mut replacement: Value) {
    if let Some(prop_slot) = schema
        .get_mut("properties")
        .and_then(Value::as_object_mut)
        .and_then(|p| p.get_mut(prop))
    {
        if let Some(desc) = prop_slot
            .as_object()
            .and_then(|o| o.get("description"))
            .cloned()
            && let Some(rep_obj) = replacement.as_object_mut()
        {
            rep_obj.entry("description".to_owned()).or_insert(desc);
        }
        *prop_slot = replacement;
    }
}

/// Attach closed-set enums, polymorphic union schemas, and numeric range constraints to
/// the Layer-1 semantic source contracts so both strict wire compilers and the Layer-4
/// runtime validator enforce them accurately.
fn apply_semantic_constraints(tool_name: &str, schema: &mut Value) {
    let string_or_object = || json!({ "anyOf": [{ "type": "string" }, { "type": "object" }] });
    match tool_name {
        "phone_control_lock" => {
            set_prop_enum(schema, "kind", &["read", "control"]);
            set_prop_enum(schema, "access", &["read", "control"]);
        }
        "phone_repl" => {
            set_prop_bounds(schema, "timeout_s", Some(json!(0.1)), Some(json!(120.0)));
        }
        "phone_help" => {
            set_prop_enum(schema, "kind", &["api", "app_guide", "list_apps"]);
        }
        "phone_find" => {
            set_prop_schema(schema, "selector", string_or_object());
        }
        "phone_observe" => {
            set_prop_enum(
                schema,
                "elements_mode",
                &["auto", "ax", "hybrid", "vision", "ocr", "none"],
            );
            set_prop_enum(schema, "image_format", &["jpeg", "png"]);
            set_prop_enum(schema, "format", &["json", "tree", "diff"]);
            set_prop_bounds(schema, "image_quality", Some(json!(1)), Some(json!(100)));
            set_prop_bounds(schema, "auto_settle_ms", Some(json!(0)), Some(json!(4000)));
        }
        "phone_act" => {
            set_prop_schema(schema, "selector", string_or_object());
            set_prop_schema(schema, "until", string_or_object());
            set_prop_schema(
                schema,
                "points",
                json!({
                    "type": "array",
                    "items": {
                        "anyOf": [
                            { "type": "array", "items": { "type": "number" } },
                            { "type": "object" }
                        ]
                    }
                }),
            );
            // Compact `phone_act` accepts integer swipe steps OR array of batch step objects.
            if schema
                .pointer("/properties/steps/type")
                .and_then(Value::as_str)
                != Some("integer")
            {
                set_prop_schema(
                    schema,
                    "steps",
                    json!({
                        "anyOf": [
                            { "type": "integer", "minimum": 1 },
                            { "type": "array", "items": { "type": "object" } }
                        ]
                    }),
                );
            }
            if schema.pointer("/properties/macro_recording").is_some() {
                set_prop_schema(schema, "macro_recording", json!({ "type": "object" }));
            }
            set_prop_enum(schema, "appearance", &["light", "dark"]);
            set_prop_enum(schema, "image_format", &["jpeg", "png"]);
            set_prop_bounds(schema, "image_quality", Some(json!(1)), Some(json!(100)));
            set_prop_bounds(schema, "latitude", Some(json!(-90.0)), Some(json!(90.0)));
            set_prop_bounds(schema, "longitude", Some(json!(-180.0)), Some(json!(180.0)));
            set_prop_bounds(schema, "target_ratio", Some(json!(0.0)), Some(json!(1.0)));
            set_prop_bounds(schema, "gap_ms", Some(json!(0)), Some(json!(2000)));
        }
        "phone_record" => {
            set_prop_enum(schema, "action", &["start", "stop", "status"]);
        }
        "phone_dnd" => {
            set_prop_enum(schema, "action", &["status", "on", "off", "toggle"]);
        }
        "phone_read" => {
            set_prop_enum(schema, "fallback", &["vision", "auto", "ocr"]);
            set_prop_enum(schema, "format", &["json", "tree", "diff"]);
            set_prop_bounds(schema, "auto_settle_ms", Some(json!(0)), Some(json!(4000)));
        }
        "phone_audio" => {
            set_prop_enum(
                schema,
                "action",
                &[
                    "transcribe",
                    "check_silence",
                    "capture",
                    "capture_and_transcribe",
                    "status",
                ],
            );
            set_prop_bounds(schema, "duration_secs", Some(json!(0.1)), Some(json!(60.0)));
        }
        "phone_canvas" => {
            set_prop_enum(schema, "op", &["observe", "act", "status"]);
            set_prop_enum(
                schema,
                "layout",
                &["auto", "horizontal", "vertical", "grid"],
            );
            set_prop_enum(
                schema,
                "elements_mode",
                &["auto", "ax", "hybrid", "vision", "ocr", "none"],
            );
        }
        _ => {}
    }
    *schema = crate::schema_compat::canonicalize_json(schema);
}

/// Canonical un-normalized Layer-1 semantic source contracts for the full 30-tool suite
/// (routing-first 5-part descriptions: what, when, when NOT + alternative, returns, caveats).
fn build_raw_tool_definitions(control_enabled: bool) -> Vec<McpToolDefinition> {
    let control_note = if control_enabled {
        "Control is ENABLED for this session."
    } else {
        "Control is DISABLED (read-only mode); pass --allow-control to enable."
    };

    let mut defs = vec![
        McpToolDefinition {
            name: "phone_devices".into(),
            description: "List all discoverable iOS devices across USB (usbmux), tunneld, saved Wi-Fi tunnels, and optional LAN mDNS (`include_mdns=true`). Use this to find device UDIDs before targeting a specific phone. Do not use it to inspect the connected phone's lock or screen state (use `phone_status`) or to pair/save an IP (use `phone_connect`). Returns device records with `udid`, `name`, `connection_type`, and transport metadata. Read-only.".into(),
            input_schema: schema_json::<DevicesParams>(),
        },
        McpToolDefinition {
            name: "phone_capabilities".into(),
            description: "Inspect supported features on this Rust CoreDevice bridge (AetherUI / AetherUI-Omega ONNX UI detector, OCR engines, HID, RemoteAX, stale-screen guard, `control_enabled`). Use this to check which capture, vision, or control features are active in the current session. Do not use it for live device lock/screen status (use `phone_status`) or troubleshooting broken pairing/DDI (use `phone_doctor`). Returns capability flags and engine versions. Read-only.".into(),
            input_schema: schema_json::<SessionOnlyParams>(),
        },
        McpToolDefinition {
            name: "phone_status".into(),
            description: "Inspect the connected iPhone's UDID, iOS version, screen dimensions, lock state, last `observation_id`, and `control_enabled`. Use this to verify device readiness or screen geometry before acting. Do not use it to enumerate all attached devices (use `phone_devices`) or run full host/device health checks (use `phone_doctor`). Returns a structured status snapshot. Read-only.".into(),
            input_schema: schema_json::<SessionOnlyParams>(),
        },
        McpToolDefinition {
            name: "phone_control_lock".into(),
            description: "Inspect, acquire, release, or FIFO-wait for the exclusive multi-agent device control lock. Use this up front for multi-step flows (`operation=\"acquire\"`), to wait cleanly on `CONTROL_LOCKED` (`operation=\"wait\", auto_acquire=true`), or to release immediately when done. Do not use it to pause HID for human typing (use `phone_pause`) or wait for UI content (use `phone_wait`). Returns lock ownership, lease TTL, and queue state. Acquire engages 12s keep-awake; release sleeps DisplayService/HID while keeping keep-awake unless `end_keep_awake=true`.".into(),
            input_schema: schema_json::<ControlLockParams>(),
        },
        McpToolDefinition {
            name: "phone_apps".into(),
            description: "List installed applications on the iPhone, optionally filtered by substring `query`. Use this to resolve an app's exact `bundle_id` before calling `phone_act(action=\"launch_app\")`. Do not use it to inspect home-screen icon pages or folders (use `phone_icons`) or to launch/terminate apps (use `phone_act`). Returns app entries with `bundle_id`, `name`, and `version`. Read-only.".into(),
            input_schema: schema_json::<AppsParams>(),
        },
        McpToolDefinition {
            name: "phone_icons".into(),
            description: "List the SpringBoard home-screen layout including pages, slots, apps, widgets, and folder children. Use this when locating icons on the home screen. Do not use it to list all installed app bundles (use `phone_apps`) or inspect foreground app UI (use `phone_observe`). Returns page/slot entries with `type`, `bundle_id`, and `name`. Read-only.".into(),
            input_schema: schema_json::<SessionOnlyParams>(),
        },
        McpToolDefinition {
            name: "phone_ax".into(),
            description: "Walk focused accessibility elements of the foreground app over RemoteAX (DTX). Use this for a lightweight foreground AX snapshot with bounded `max_elements`. Do not use it for the full accessibility tree with Vision/OCR fallback (use `phone_read`), targeted selector queries (use `phone_find`), or screenshots (use `phone_observe`). Returns element roles, labels, and frames. Read-only.".into(),
            input_schema: schema_json::<AxParams>(),
        },
        McpToolDefinition {
            name: "phone_push".into(),
            description: format!("Upload one local file into an iPhone CoreDevice file-service domain or USB AFC path. Use this to copy test assets or documents onto the device. Do not use it to download files or list remote directories (use `phone_pull`). Returns transfer metadata and destination path. Mutating action ({control_note})."),
            input_schema: schema_json::<PushParams>(),
        },
        McpToolDefinition {
            name: "phone_pull".into(),
            description: "Download one file from an iPhone CoreDevice file-service domain or USB AFC, or list remote directory entries (`list_only=true`). Use this to retrieve device files or inspect app containers (`house_arrest`). Do not use it to upload local files (use `phone_push`). Returns local destination metadata or directory entries. Read-only.".into(),
            input_schema: schema_json::<PullParams>(),
        },
        McpToolDefinition {
            name: "phone_observe".into(),
            description: "Capture the current iPhone screen and extract clickable `@e1..@eN` elements via AetherUI / AetherUI-Omega ONNX UI detector, RemoteAX, and OCR (`elements_mode`: auto, ax, hybrid, vision, ocr, none). Use this as the primary step in the observe-act loop when you need visual context or element refs. Do not use it when you only need the raw AX tree without a screenshot (use `phone_read`), a single selector match (use `phone_find`), or multi-device tiled capture (use `phone_canvas`). Returns `observation_id`, `elements_engine`, elements (`ref`, `role`, `label`, `value` including toggle switch `\"on\"`/`\"off\"` states, `bounds`, `center`, `coord_source`), and optional inline JPEG/PNG with Set-of-Mark badges. Read-only.".into(),
            input_schema: schema_json::<ObserveParams>(),
        },
        McpToolDefinition {
            name: "phone_act".into(),
            description: format!("Perform one UI, HID, or device action (`tap`, `double_tap`, `long_press`, `fill`, `swipe`, `drag`, `stroke`, `strokes`, `svg_path`, `slider`, `type_text`, `press_key`, `press_button`, `home`, `rotate`, `launch_app`, `terminate_app`, `ax_press`, `ax_action`, `handle_alert`, `clipboard_set`, `pinch`, `scroll`, `webview_eval`, `open_url`, `install_app`, `uninstall_app`, `set_location`, `clear_location`, `set_appearance`). Use this for single actions targeting an observed `ref`/`label`/coordinate. Do not use it for multi-step flows (use `phone_batch` or `phone_script`), passwords/PINs/OTPs (use `phone_fill_secret`), or multi-device actions (use `phone_canvas`). Returns action outcome and optional post-action observation. Mutating ({control_note})."),
            input_schema: schema_json::<ActParams>(),
        },
        McpToolDefinition {
            name: "phone_batch".into(),
            description: format!("Execute ordered action/sleep/observe/assert/when steps with `{{{{arg}}}}` templates, a Maestro YAML/JSON `flow_yaml`, a `macro_recording` replay, bounded BFS UI exploration (`explore=true`), or an autonomous VLM sub-agent (`pilot_goal`). Use this to run multi-step workflows in one round-trip. Do not use it for a single tap/type action (use `phone_act`) or general JS logic (use `phone_script`). Returns per-step `results`, `steps_executed`, and optional final observation. Mutating ({control_note})."),
            input_schema: schema_json::<BatchParams>(),
        },
        McpToolDefinition {
            name: "phone_pause".into(),
            description: "Release virtual HID temporarily so the human owner can type safely on the iPhone without latching a persistent halt. Use this when handing control back to the user for manual input. Do not use it to wait for Face ID/PIN auth completion (use `phone_wait_auth`) or to release the multi-agent control lock (use `phone_control_lock`). Returns pause confirmation. Persistent halts require local CLI `agent-iphone stop`.".into(),
            input_schema: schema_json::<PauseParams>(),
        },
        McpToolDefinition {
            name: "phone_wait".into(),
            description: "Poll screen observations until a UI condition matches (`text`, `label`, `identifier`, `gone_text`, or `screen_changed`) or `timeout` expires. Use this after navigation or loading spinners to wait for on-screen UI state. Do not use it for Face ID/PIN human authentication (use `phone_wait_auth`) or screenshot-free lock/unlock waiting (use `phone_wait_ready`). Returns matched observation and elapsed time. Read-only.".into(),
            input_schema: schema_json::<WaitParams>(),
        },
        McpToolDefinition {
            name: "phone_wait_auth".into(),
            description: "Release virtual HID (restoring the iOS software keyboard) and block until human Face ID, PIN, or passcode authentication completes and the screen settles. Use this whenever a biometric or passcode prompt blocks automation. Do not use it for general UI text polling (use `phone_wait`) or non-auth manual typing (use `phone_pause`). Returns post-auth status and optional screenshot.".into(),
            input_schema: schema_json::<WaitAuthParams>(),
        },
        McpToolDefinition {
            name: "phone_wait_ready".into(),
            description: "Wait without taking screenshots until the iPhone is ready for control: `control_lock` free (event-driven), unlocked, unpaused, and any `gone_bundle_id`/`gone_app` exited, with optional atomic `auto_acquire=true`. Use this when waiting for a busy or locked phone before starting work. Do not use it to poll for on-screen UI text (use `phone_wait`) or to manually inspect/release locks (use `phone_control_lock`). Returns readiness state and optional acquired lock lease.".into(),
            input_schema: schema_json::<WaitReadyParams>(),
        },
        McpToolDefinition {
            name: "phone_doctor".into(),
            description: "Run workstation and optional iPhone readiness checks covering pairing, Developer Mode, Cryptex DDI inspection/mount (`install_ddi=true`), AetherUI / AetherUI-Omega vision & OCR readiness, RemoteAX, and Wi-Fi. Use this to diagnose setup or connectivity issues. Do not use it to collect a full diagnostic bundle/pcap/MITM trace (use `phone_diagnose`) or read live logs (use `phone_syslog`). Returns structured `checks` report. `reset_stream=true` or `install_ddi=true` requires control.".into(),
            input_schema: schema_json::<DoctorParams>(),
        },
        McpToolDefinition {
            name: "phone_read".into(),
            description: "Read the iPhone's full accessibility tree over RemoteAX with exact logical-point frames (`id`, `role`, `label`, `value`, `identifier`, `frame`, `traits`, `enabled`, `focused`), with optional `fallback=\"vision\"` (`auto`/`ocr`) on canvas/Metal apps. Use this when you need complete structured UI hierarchy without screenshot overhead. Do not use it when you need a visual screenshot or SoM image (use `phone_observe`) or a single selector match (use `phone_find`). Returns structured element tree. Read-only.".into(),
            input_schema: schema_json::<ReadParams>(),
        },
        McpToolDefinition {
            name: "phone_find".into(),
            description: "Find accessibility-tree elements matching a `selector` string or object (e.g. `General` or `label~=\"Wi\" role=button`). Use this to locate specific UI controls quickly without dumping the entire tree. Do not use it to capture a screenshot (use `phone_observe`) or read the full tree (use `phone_read`). Returns matching elements with frames and refs. Read-only.".into(),
            input_schema: schema_json::<FindParams>(),
        },
        McpToolDefinition {
            name: "phone_syslog".into(),
            description: "Capture and incrementally read the iPhone's live system log ring buffer with `after` sequence cursor and `apps`/`processes`/`pid`/`level`/`grep` filters. Use this to inspect live runtime logs while reproducing app behavior. Do not use it for historical `.ips`/`.crash` crash logs (use `phone_crashes`) or full diagnostic bundles (use `phone_diagnose`). Returns log entries and next `seq` cursor. Read-only.".into(),
            input_schema: schema_json::<SyslogParams>(),
        },
        McpToolDefinition {
            name: "phone_record".into(),
            description: format!("Record the iPhone screen directly to an HEVC MP4 file without ffmpeg (`action`: `start`, `stop`, `status`). Use this to capture video evidence of an automation run. Do not use it for single screenshots (use `phone_observe`) or system audio capture (use `phone_audio`). Returns recording state and confined MP4 output path. `start`/`stop` require control ({control_note})."),
            input_schema: schema_json::<RecordParams>(),
        },
        McpToolDefinition {
            name: "phone_script".into(),
            description: format!("Run an embedded QuickJS Code Mode JavaScript script (`code`), invoke a saved script (`name`), or list/inspect saved scripts (`list_only`/`show`) in one call. Use this for branching logic, loops, or multi-step observe-act orchestration without extra LLM turns. Do not use it for a single UI action (use `phone_act`) or declarative Maestro YAML flows (use `phone_batch`). Returns script return value and execution telemetry. Synchronous JS only (no async/Promise); {control_note}."),
            input_schema: schema_json::<ScriptParams>(),
        },
        McpToolDefinition {
            name: "phone_dnd".into(),
            description: format!("Inspect iPhone Do Not Disturb / Focus availability (`action=\"status\"` returns `supported: false, applied_to_device: false`). Use this only to check DND capability status. Do not use it expecting CoreDevice to toggle Focus/DND: mutating actions (`on`/`off`/`toggle`) fail closed with `DND_DEVICE_UNSUPPORTED` because iOS CoreDevice exposes no Focus mutation service (toggle via Control Center UI with `phone_act` if needed). {control_note}."),
            input_schema: schema_json::<DndParams>(),
        },
        McpToolDefinition {
            name: "phone_connect".into(),
            description: format!("Verify and save a direct Wi-Fi IP or Tailscale WAN `tailnet_ip`, list/remove saved device addresses, or USB-pair (`action=\"pair\"`) to cache `remote_<UDID>.plist`. Use this to establish or manage network connectivity to a paired iPhone. Do not use it to enumerate currently attached USB/mDNS devices (use `phone_devices`) or inspect live device status (use `phone_status`). Returns saved connection records. Mutating actions (`pair`/`connect`/`remove`) require control ({control_note})."),
            input_schema: schema_json::<ConnectParams>(),
        },
        McpToolDefinition {
            name: "phone_diagnose".into(),
            description: "Collect a secret-redacted diagnostic report JSON inside the private runtime directory, with optional `pcapd` traffic capture, Wi-Fi HTTPS MITM proxy control (`mitm_action`), structured Live Activities, read-only WebView inspection (`webview_mode`), remote file listing, and `ScreenHistory`. Use this for deep bug reports or network/WebView forensics. Do not use it for quick readiness checks (use `phone_doctor`), live syslog streaming (use `phone_syslog`), or crash summaries (use `phone_crashes`). Returns report path and requested diagnostic payloads. MITM mutations require control.".into(),
            input_schema: schema_json::<DiagnoseParams>(),
        },
        McpToolDefinition {
            name: "phone_crashes".into(),
            description: "List and summarize iOS `.ips`/`.crash` crash reports from the connected device with optional `process`, `limit`, and `include_retired` filters. Use this to investigate app crashes after a failure. Do not use it for live system log streaming (use `phone_syslog`) or full diagnostic bundles (use `phone_diagnose`). Returns crash report metadata and summaries. Read-only.".into(),
            input_schema: schema_json::<CrashesParams>(),
        },
        McpToolDefinition {
            name: "phone_fill_secret".into(),
            description: format!("Inject a credential, PIN, or OTP into the focused iPhone field using an opaque `handle` URI (`env://`, `vault://`, `keychain://`) without exposing raw secret text in tool arguments or logs. Use this for every password, PIN, or secret entry. Do not use it for non-sensitive text (use `phone_act`). Returns injection outcome without echoing the secret. Never cold-auto-acquires a lock (hold a lock first); mutating ({control_note})."),
            input_schema: schema_json::<FillSecretParams>(),
        },
        McpToolDefinition {
            name: "phone_manage_workflows".into(),
            description: "List, enable, disable, or set active MCP tool workflow groups (`core`, `input`, `vision`, `safety`, `diagnostics`, `audio`) and emit `notifications/tools/list_changed`. Use this to scope the exposed tool catalog to the groups needed for your task. Do not use it for device control (use `phone_act`) or lock coordination (use `phone_control_lock`). Returns active workflow groups and tool counts. Always remains callable.".into(),
            input_schema: schema_json::<ManageWorkflowsParams>(),
        },
        McpToolDefinition {
            name: "phone_audio".into(),
            description: "Capture live CoreDevice iPhone system audio (`capture`, `capture_and_transcribe`) or inspect/transcribe a confined local WAV file (`status`, `check_silence`, `transcribe`) with a `-50 dB` RMS silence gate and local `whisper.cpp`. Use this to verify audio playback or transcribe speech from the iPhone. Do not use it for screen video recording (use `phone_record`). Returns RMS dBFS metrics, WAV path, and transcript text. Audio paths are strictly confined to the runtime directory.".into(),
            input_schema: schema_json::<AudioParams>(),
        },
        McpToolDefinition {
            name: "phone_canvas".into(),
            description: format!("Orchestrate multiple devices concurrently (`agent-canvas/v1`): `op=\"observe\"` tiles N devices into one composite PNG + namespaced element tree (`ios:<udid>:e1`, `iphone:e1`), `op=\"act\"` dispatches concurrent multi-device actions ({control_note}), and `op=\"status\"` inspects fleet locks/estop. Use this only when coordinating 2+ devices together. Do not use it for single-device observation (use `phone_observe`) or single-device input (use `phone_act`). Returns composite image, per-device tiles, and isolated error statuses."),
            input_schema: schema_json::<CanvasParams>(),
        },
    ];

    for def in &mut defs {
        apply_semantic_constraints(&def.name, &mut def.input_schema);
    }
    defs
}

fn build_raw_compact_tool_definitions(control_enabled: bool) -> Vec<McpToolDefinition> {
    let control_note = if control_enabled {
        "Control is ENABLED for this session."
    } else {
        "Control is DISABLED (read-only mode); pass --allow-control to enable."
    };

    let mut defs = vec![
        McpToolDefinition {
            name: "phone_describe".into(),
            description: "Inspect read-only device, app, accessibility, log, crash, WebView, file, traffic, history, appearance, live-activity, clipboard, alert, or MITM status multiplexed by `op`. Use this for any read-only query that does not need a screenshot. Do not use it for screenshots/SoM observation (use `phone_observe`), UI mutations (use `phone_act`), or locks/waits/recording (use `phone_control`). Returns the operation-specific JSON payload. Read-only.".into(),
            input_schema: schema_json::<CompactDescribeParams>(),
        },
        McpToolDefinition {
            name: "phone_observe".into(),
            description: "Capture the current iPhone screen and extract clickable `@e1..@eN` elements via AetherUI / AetherUI-Omega ONNX UI detector, RemoteAX, and OCR (`elements_mode`: auto, ax, hybrid, vision, ocr, none). Use this whenever you need visual context or fresh element refs before acting. Do not use it for non-visual status/tree/log queries (use `phone_describe`) or mutations (use `phone_act`). Returns `observation_id`, `elements_engine`, elements (`ref`, `role`, `label`, `value` including toggle switch `\"on\"`/`\"off\"` states, `bounds`, `center`, `coord_source`), and optional inline image with Set-of-Mark badges. Read-only.".into(),
            input_schema: schema_json::<ObserveParams>(),
        },
        McpToolDefinition {
            name: "phone_act".into(),
            description: format!("Perform UI, HID, app, file, DND, secret-fill (`action=\"fill_secret\"`), or batched (`action=\"batch\"`) actions on the iPhone. Use this for taps, typing, swipes, drawing (`stroke`/`strokes`/`svg_path`), app/URL/location/appearance controls, and file push/pull. Do not use it for read-only inspection (use `phone_describe`/`phone_observe`), QuickJS scripts (use `phone_eval`), or locks/waits/recording (use `phone_control`). Returns action outcome and optional post-action observation. Mutating ({control_note})."),
            input_schema: schema_json::<CompactActParams>(),
        },
        McpToolDefinition {
            name: "phone_eval".into(),
            description: format!("Run an embedded QuickJS Code Mode automation script (`code`) or saved script (`name`/`list_only`/`show`) in one call. Use this for loops, branching, or multi-step automation in a single round-trip. Do not use it for a single UI action (use `phone_act`) or simple read-only inspection (use `phone_describe`). Returns script output and telemetry. Synchronous JS only; {control_note}."),
            input_schema: schema_json::<ScriptParams>(),
        },
        McpToolDefinition {
            name: "phone_control".into(),
            description: "Coordinate device lifecycle and synchronization multiplexed by `op`: `lock`, `pause`, `wait`, `wait_auth`, `wait_ready`, `connect`, `record`, `estop` (status only), `flow`, `explore`, `pilot`, or `mitm`. Use this for locks, waits, pairing, recording, and flow/explore/pilot runs. Do not use it for read-only queries (use `phone_describe`), screenshots (use `phone_observe`), or single UI input actions (use `phone_act`). Returns operation state; operator-only halts remain local CLI only.".into(),
            input_schema: schema_json::<CompactControlParams>(),
        },
    ];

    for def in &mut defs {
        apply_semantic_constraints(&def.name, &mut def.input_schema);
    }
    defs
}

fn build_raw_code_tool_definitions(control_enabled: bool) -> Vec<McpToolDefinition> {
    let control_note = if control_enabled {
        "Control is ENABLED for this session."
    } else {
        "Control is DISABLED (read-only mode); mutating phone.* calls fail closed with CONTROL_DISABLED."
    };

    let mut defs = vec![
        McpToolDefinition {
            name: "phone_repl".into(),
            description: format!(
                "Evaluate synchronous JavaScript in a persistent sticky QuickJS session (16 MiB cap, 10m idle TTL) with the `phone.*` iOS automation API (`observe`, `readTree`, `readDiff`, `find`, `tap`, `fill`, `swipe`, `scroll`, `openApp`, `waitFor`, `appGuide`, `help`, `replStatus`, `replReset`, `taintStatus`, `yieldStatus`). Top-level `var`/`globalThis` bindings persist across calls and auto-wipe fail-closed on taint escalation, human pause/stop, control-lock loss, human yield, or `reset=true`. Use `phone_help` or `phone.help(topic)` to discover methods lazily. {control_note}"
            ),
            input_schema: schema_json::<ReplParams>(),
        },
        McpToolDefinition {
            name: "phone_help".into(),
            description: "Inspect QuickJS `phone.*` API documentation (`kind=\"api\"`, optional `topic`), retrieve lazy <400-char iOS app micro-guides (`kind=\"app_guide\"`, `app=\"Settings\"` or bundle ID), or list available app guides (`kind=\"list_apps\"`). Use this instead of guessing API signatures or app-specific navigation quirks. Read-only.".into(),
            input_schema: schema_json::<HelpParams>(),
        },
    ];

    for def in &mut defs {
        apply_semantic_constraints(&def.name, &mut def.input_schema);
    }
    defs
}

fn build_raw_repl_tool_definitions(control_enabled: bool) -> Vec<McpToolDefinition> {
    let control_note = if control_enabled {
        "Control is ENABLED for this session."
    } else {
        "Control is DISABLED (read-only mode); mutating phone.* calls fail closed with CONTROL_DISABLED."
    };

    let mut defs = vec![McpToolDefinition {
        name: "phone_repl".into(),
        description: format!(
            "Single-tool persistent sticky QuickJS REPL (16 MiB cap, 10m idle TTL) for iOS automation via the `phone.*` API. Call `phone.help(topic?)` for runtime API docs (`overview`, `read`, `act`, `observe`, `repl`, `guides`, `safety`) and `phone.appGuide(bundleOrName)` for lazy <400-char iOS app micro-guides. Top-level `var`/`globalThis` bindings persist across calls and auto-wipe fail-closed on taint escalation, human pause/stop, control-lock loss, human yield, or `reset=true`. Synchronous JS only (no async/Promise). {control_note}"
        ),
        input_schema: schema_json::<ReplParams>(),
    }];

    for def in &mut defs {
        apply_semantic_constraints(&def.name, &mut def.input_schema);
    }
    defs
}

/// Layer-1 semantic source contracts before target-profile wire compilation.
pub fn build_semantic_tool_definitions(
    control_enabled: bool,
    tool_profile: ToolProfile,
) -> Vec<McpToolDefinition> {
    match tool_profile {
        ToolProfile::Full => build_raw_tool_definitions(control_enabled),
        ToolProfile::Compact => build_raw_compact_tool_definitions(control_enabled),
        ToolProfile::Code => build_raw_code_tool_definitions(control_enabled),
        ToolProfile::Repl => build_raw_repl_tool_definitions(control_enabled),
    }
}

/// Canonical list of `phone_*` MCP tool definitions (Gemini-safe default normalization).
pub fn build_tool_definitions(control_enabled: bool) -> Vec<McpToolDefinition> {
    build_tool_definitions_for_profiles(
        control_enabled,
        crate::schema_compat::SchemaProfile::Gemini,
        ToolProfile::Full,
    )
}

/// Compact 5-tool MCP surface (`--profile compact`) for token-efficient LLM agents:
/// `phone_describe`, `phone_observe`, `phone_act`, `phone_eval`, `phone_control`.
pub fn build_compact_tool_definitions(control_enabled: bool) -> Vec<McpToolDefinition> {
    build_tool_definitions_for_profiles(
        control_enabled,
        crate::schema_compat::SchemaProfile::Gemini,
        ToolProfile::Compact,
    )
}

/// Code Mode 2-tool MCP surface (`--profile code`): `phone_repl` + `phone_help`.
pub fn build_code_tool_definitions(control_enabled: bool) -> Vec<McpToolDefinition> {
    build_tool_definitions_for_profiles(
        control_enabled,
        crate::schema_compat::SchemaProfile::Gemini,
        ToolProfile::Code,
    )
}

/// Single-tool REPL MCP surface (`--profile repl`): `phone_repl` with built-in `phone.help()`.
pub fn build_repl_tool_definitions(control_enabled: bool) -> Vec<McpToolDefinition> {
    build_tool_definitions_for_profiles(
        control_enabled,
        crate::schema_compat::SchemaProfile::Gemini,
        ToolProfile::Repl,
    )
}

/// Build tool definitions normalized for a specific [`crate::SchemaProfile`] (full profile).
pub fn build_tool_definitions_for_profile(
    control_enabled: bool,
    profile: crate::schema_compat::SchemaProfile,
) -> Vec<McpToolDefinition> {
    build_tool_definitions_for_profiles(control_enabled, profile, ToolProfile::Full)
}

/// Build tool definitions for both a [`crate::SchemaProfile`] and a [`ToolProfile`] (`full` or `compact`).
///
/// On strict profiles (`OpenAiStrict`, `AnthropicStrict`, `DeepSeekStrict`), tools whose
/// schemas cannot be compiled fail closed and are withheld rather than publishing raw
/// uncompiled source schemas.
pub fn build_tool_definitions_for_profiles(
    control_enabled: bool,
    schema_profile: crate::schema_compat::SchemaProfile,
    tool_profile: ToolProfile,
) -> Vec<McpToolDefinition> {
    let base = build_semantic_tool_definitions(control_enabled, tool_profile);
    let strict_profile = matches!(
        schema_profile,
        crate::schema_compat::SchemaProfile::OpenAiStrict
            | crate::schema_compat::SchemaProfile::AnthropicStrict
            | crate::schema_compat::SchemaProfile::DeepSeekStrict
    );
    let opts = crate::schema_compat::CompileOptions {
        allow_lossy_widening: !strict_profile,
    };
    base.into_iter()
        .filter_map(|mut tool| {
            let compiled = crate::schema_compat::compile_schema_with_options(
                &tool.input_schema,
                schema_profile,
                opts,
            );
            let wire = compiled.wire_schema?;
            tool.input_schema = wire;
            Some(tool)
        })
        .collect()
}

/// Filter tool definitions by an optional comma-separated allowlist.
pub fn filter_tools(
    tools: Vec<McpToolDefinition>,
    allowlist: Option<&[String]>,
) -> Vec<McpToolDefinition> {
    let Some(allowed) = allowlist else {
        return tools;
    };
    if allowed.is_empty() {
        return tools;
    }
    tools
        .into_iter()
        .filter(|t| allowed.iter().any(|a| a.eq_ignore_ascii_case(&t.name)))
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Wave 3 Schema Contracts: `phone_glimpse`, `privacy_curtain`, & SEP-1865 MCP Apps Metadata
// ---------------------------------------------------------------------------------------------

/// SEP-1865 MCP Apps UI extension protocol version.
pub const SEP_1865_UI_PROTOCOL_VERSION: &str = "2026-01-26";

/// Parameters for `phone_glimpse` (fast visual + AX delta/glimpse capture contract).
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct PhoneGlimpseParams {
    /// Capture mode: `delta` (default), `full`, or `thumbnail`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    /// Maximum image edge in pixels for the glimpse frame (default: `768`, capped at `1280`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_dim: Option<u32>,
    /// Include inline base64 image in the response (default: `true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include_image: Option<bool>,
    /// Include compact AX tree diff against the previous glimpse (default: `true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include_diff: Option<bool>,
    /// Optional natural-language SigLIP / semantic query to rank visible UI targets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query: Option<String>,
    /// Apply PII/NER screenshot + text redaction before returning the glimpse.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub privacy_redact: Option<bool>,
    /// Wrap untrusted on-screen text in `<untrusted>...</untrusted>` fences.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fence_untrusted: Option<bool>,
    /// Private per-worker key when several workers share this MCP connection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_key: Option<String>,
    /// Optional target device UDID/serial for multi-device fleet routing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udid: Option<String>,
}

/// Parameters for `privacy_curtain` (fail-closed live mirror & capture masking control).
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct PrivacyCurtainParams {
    /// Curtain operation: `status` (default), `enable`, or `disable`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action: Option<String>,
    /// Optional human-readable reason recorded when enabling the privacy curtain.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Redaction mode for sensitive pixels: `curtain` (default), `solid`, or `blur`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mask_style: Option<String>,
    /// Private per-worker key when several workers share this MCP connection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_key: Option<String>,
    /// Optional target device UDID/serial for multi-device fleet routing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udid: Option<String>,
}

/// Return the compiled JSON Schema for [`PhoneGlimpseParams`].
pub fn phone_glimpse_schema() -> Value {
    let mut schema = schema_json::<PhoneGlimpseParams>();
    set_prop_enum(&mut schema, "mode", &["delta", "full", "thumbnail"]);
    schema
}

/// Return the compiled JSON Schema for [`PrivacyCurtainParams`].
pub fn privacy_curtain_schema() -> Value {
    let mut schema = schema_json::<PrivacyCurtainParams>();
    set_prop_enum(&mut schema, "action", &["status", "enable", "disable"]);
    set_prop_enum(&mut schema, "mask_style", &["curtain", "solid", "blur"]);
    schema
}

/// Return SEP-1865 `_meta.ui` metadata for tools bound to the live-mirror MCP App.
pub fn tool_ui_meta(tool_name: &str) -> Option<Value> {
    match tool_name {
        "phone_observe" | "phone_canvas" => Some(json!({
            "ui": {
                "resourceUri": crate::workflows::LIVE_MIRROR_RESOURCE_URI,
            }
        })),
        _ => None,
    }
}

/// Serialize an [`McpToolDefinition`] for `tools/list`, attaching SEP-1865 `_meta.ui.resourceUri`
/// for interactive visual tools while keeping deterministic field ordering.
pub fn tool_definition_to_json(def: &McpToolDefinition) -> Value {
    let mut obj = Map::new();
    obj.insert("name".into(), Value::String(def.name.clone()));
    obj.insert("description".into(), Value::String(def.description.clone()));
    obj.insert("inputSchema".into(), def.input_schema.clone());
    if let Some(meta) = tool_ui_meta(&def.name) {
        obj.insert("_meta".into(), meta);
    }
    Value::Object(obj)
}

// ---------------------------------------------------------------------------------------------
// MCP 2025-11-25 Elicitation (`elicitation/create`, form + url modes)
// ---------------------------------------------------------------------------------------------

/// Client-declared elicitation support (`initialize.params.capabilities.elicitation`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClientElicitationCaps {
    pub form: bool,
    pub url: bool,
}

impl ClientElicitationCaps {
    /// Parse client capabilities. `"elicitation": {}` means form mode only (spec back-compat).
    pub fn from_client_capabilities(caps: &Value) -> Self {
        let Some(e) = caps.get("elicitation").and_then(Value::as_object) else {
            return Self::default();
        };
        let form = e.contains_key("form") || e.is_empty();
        let url = e.contains_key("url");
        Self { form, url }
    }

    pub const fn any(self) -> bool {
        self.form || self.url
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum ElicitationError {
    /// Client did not declare the needed elicitation mode.
    Unsupported(&'static str),
    /// Form mode MUST NOT collect secrets (PIN / OTP / passcode ...): hand off via URL / `phone_wait_auth`.
    SensitiveField(String),
    InvalidSchema(String),
    InvalidUrl(String),
    InvalidResponse(String),
}

impl ElicitationError {
    pub fn message(&self) -> String {
        match self {
            Self::Unsupported(m) => format!("Client does not support elicitation mode '{m}'"),
            Self::SensitiveField(f) => format!(
                "Refusing to request sensitive field '{f}' via form elicitation; use phone_wait_auth / URL mode"
            ),
            Self::InvalidSchema(m) => format!("Invalid elicitation schema: {m}"),
            Self::InvalidUrl(m) => format!("Invalid elicitation URL: {m}"),
            Self::InvalidResponse(m) => format!("Invalid elicitation response: {m}"),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum ElicitationFieldKind {
    String {
        min_length: Option<u64>,
        max_length: Option<u64>,
    },
    Number {
        minimum: Option<f64>,
        maximum: Option<f64>,
    },
    Integer {
        minimum: Option<i64>,
        maximum: Option<i64>,
    },
    Boolean {
        default: Option<bool>,
    },
    Enum {
        values: Vec<String>,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct ElicitationField {
    pub name: String,
    pub title: Option<String>,
    pub description: Option<String>,
    pub required: bool,
    pub kind: ElicitationFieldKind,
}

/// Flat primitive-only `requestedSchema` (the only shape MCP form elicitation permits).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ElicitationSchema {
    pub fields: Vec<ElicitationField>,
}

fn is_sensitive_field_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    let segments: Vec<&str> = lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|s| !s.is_empty())
        .collect();
    const EXACT: &[&str] = &["pin", "otp", "cvv", "cvc", "ssn", "2fa", "mfa", "totp"];
    const SUBSTR: &[&str] = &[
        "password",
        "passwd",
        "passcode",
        "secret",
        "token",
        "credential",
        "apikey",
        "seed",
        "mnemonic",
        "privatekey",
    ];
    segments.iter().any(|s| EXACT.contains(s))
        || SUBSTR
            .iter()
            .any(|w| lower.replace(['_', '-'], "").contains(w))
}

impl ElicitationSchema {
    /// Canonical risky-action confirmation form: required boolean `confirm` + optional note.
    pub fn confirmation() -> Self {
        Self {
            fields: vec![
                ElicitationField {
                    name: "confirm".into(),
                    title: Some("Confirm".into()),
                    description: Some("Allow this action to proceed?".into()),
                    required: true,
                    kind: ElicitationFieldKind::Boolean {
                        default: Some(false),
                    },
                },
                ElicitationField {
                    name: "note".into(),
                    title: Some("Note".into()),
                    description: Some("Optional comment for the audit log".into()),
                    required: false,
                    kind: ElicitationFieldKind::String {
                        min_length: None,
                        max_length: Some(280),
                    },
                },
            ],
        }
    }

    /// Non-sensitive human disambiguation form (`ask_human`) with a free-text `answer` field.
    pub fn ask_human(description: &str) -> Self {
        Self {
            fields: vec![ElicitationField {
                name: "answer".into(),
                title: Some("Answer".into()),
                description: Some(description.to_string()),
                required: true,
                kind: ElicitationFieldKind::String {
                    min_length: Some(1),
                    max_length: Some(500),
                },
            }],
        }
    }

    pub fn validate(&self) -> Result<(), ElicitationError> {
        if self.fields.is_empty() || self.fields.len() > 16 {
            return Err(ElicitationError::InvalidSchema(
                "form must have 1..=16 fields".into(),
            ));
        }
        let mut seen = std::collections::HashSet::new();
        for f in &self.fields {
            if f.name.is_empty() || !seen.insert(f.name.as_str()) {
                return Err(ElicitationError::InvalidSchema(format!(
                    "empty or duplicate field '{}'",
                    f.name
                )));
            }
            if is_sensitive_field_name(&f.name) {
                return Err(ElicitationError::SensitiveField(f.name.clone()));
            }
            if let ElicitationFieldKind::Enum { values } = &f.kind {
                if values.is_empty() {
                    return Err(ElicitationError::InvalidSchema(format!(
                        "enum field '{}' has no values",
                        f.name
                    )));
                }
            }
        }
        Ok(())
    }

    pub fn to_json(&self) -> Value {
        let mut props = Map::new();
        let mut required = Vec::new();
        for f in &self.fields {
            let mut p = Map::new();
            match &f.kind {
                ElicitationFieldKind::String {
                    min_length,
                    max_length,
                } => {
                    p.insert("type".into(), "string".into());
                    if let Some(v) = min_length {
                        p.insert("minLength".into(), (*v).into());
                    }
                    if let Some(v) = max_length {
                        p.insert("maxLength".into(), (*v).into());
                    }
                }
                ElicitationFieldKind::Number { minimum, maximum } => {
                    p.insert("type".into(), "number".into());
                    if let Some(v) = minimum {
                        p.insert("minimum".into(), (*v).into());
                    }
                    if let Some(v) = maximum {
                        p.insert("maximum".into(), (*v).into());
                    }
                }
                ElicitationFieldKind::Integer { minimum, maximum } => {
                    p.insert("type".into(), "integer".into());
                    if let Some(v) = minimum {
                        p.insert("minimum".into(), (*v).into());
                    }
                    if let Some(v) = maximum {
                        p.insert("maximum".into(), (*v).into());
                    }
                }
                ElicitationFieldKind::Boolean { default } => {
                    p.insert("type".into(), "boolean".into());
                    if let Some(v) = default {
                        p.insert("default".into(), (*v).into());
                    }
                }
                ElicitationFieldKind::Enum { values } => {
                    p.insert("type".into(), "string".into());
                    p.insert("enum".into(), Value::from(values.clone()));
                }
            }
            if let Some(t) = &f.title {
                p.insert("title".into(), t.clone().into());
            }
            if let Some(d) = &f.description {
                p.insert("description".into(), d.clone().into());
            }
            if f.required {
                required.push(Value::String(f.name.clone()));
            }
            props.insert(f.name.clone(), Value::Object(p));
        }
        let mut schema = json!({ "type": "object", "properties": props });
        if !required.is_empty() {
            schema["required"] = Value::Array(required);
        }
        schema
    }
}

/// Build an `elicitation/create` form-mode JSON-RPC request.
pub fn build_form_elicitation_request(
    id: Value,
    message: &str,
    schema: &ElicitationSchema,
    caps: ClientElicitationCaps,
) -> Result<Value, ElicitationError> {
    if !caps.form {
        return Err(ElicitationError::Unsupported("form"));
    }
    schema.validate()?;
    Ok(json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "elicitation/create",
        "params": {
            "mode": "form",
            "message": message,
            "requestedSchema": schema.to_json(),
        }
    }))
}

/// Build an `elicitation/create` URL-mode request (auth / sensitive-interaction handoff).
/// Only `https://` URLs and loopback `http://` URLs without userinfo are accepted.
pub fn build_url_elicitation_request(
    id: Value,
    message: &str,
    url: &str,
    elicitation_id: &str,
    caps: ClientElicitationCaps,
) -> Result<Value, ElicitationError> {
    if !caps.url {
        return Err(ElicitationError::Unsupported("url"));
    }
    let rest = url
        .strip_prefix("https://")
        .map(|r| (true, r))
        .or_else(|| url.strip_prefix("http://").map(|r| (false, r)))
        .ok_or_else(|| {
            ElicitationError::InvalidUrl("scheme must be https or loopback http".into())
        })?;
    let authority = rest.1.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() || authority.contains('@') || url.chars().any(char::is_control) {
        return Err(ElicitationError::InvalidUrl(
            "empty host, userinfo, or control characters".into(),
        ));
    }
    let host = authority
        .strip_prefix('[')
        .and_then(|r| r.split(']').next())
        .unwrap_or_else(|| authority.rsplit_once(':').map_or(authority, |(h, _)| h));
    let loopback = matches!(host, "127.0.0.1" | "localhost" | "::1");
    if !rest.0 && !loopback {
        return Err(ElicitationError::InvalidUrl(
            "plain http is only allowed for loopback hosts".into(),
        ));
    }
    if elicitation_id.is_empty() {
        return Err(ElicitationError::InvalidSchema(
            "elicitationId is empty".into(),
        ));
    }
    Ok(json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "elicitation/create",
        "params": {
            "mode": "url",
            "message": message,
            "url": url,
            "elicitationId": elicitation_id,
        }
    }))
}

/// Build `notifications/elicitation/complete` for a URL-mode elicitation.
pub fn build_elicitation_complete_notification(elicitation_id: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "method": "notifications/elicitation/complete",
        "params": { "elicitationId": elicitation_id }
    })
}

/// Build a structured fallback directive when the connected MCP client does not advertise
/// `elicitation` capability (falls back cleanly to `phone_wait_auth` / `ApprovalCard`).
pub fn build_elicitation_fallback_guidance(mode: &str, message: &str, action_hint: &str) -> Value {
    json!({
        "elicitation_supported": false,
        "requested_mode": mode,
        "fallback_tool": action_hint,
        "message": message,
        "approval_flow": "approval_card_or_wait_auth",
    })
}

#[derive(Debug, Clone, PartialEq)]
pub enum ElicitationOutcome {
    Accepted(Map<String, Value>),
    Declined,
    Cancelled,
}

impl ElicitationOutcome {
    /// `true` only for an accepted form whose boolean `confirm` field is `true`.
    pub fn is_confirmed(&self) -> bool {
        matches!(self, Self::Accepted(c) if c.get("confirm").and_then(Value::as_bool) == Some(true))
    }
}

/// Parse and validate a client's `ElicitResult` (`action` + `content`) against `schema`.
/// Pass `None` for URL-mode responses (no content expected).
pub fn parse_elicitation_result(
    schema: Option<&ElicitationSchema>,
    result: &Value,
) -> Result<ElicitationOutcome, ElicitationError> {
    let action = result
        .get("action")
        .and_then(Value::as_str)
        .ok_or_else(|| ElicitationError::InvalidResponse("missing action".into()))?;
    match action {
        "decline" => return Ok(ElicitationOutcome::Declined),
        "cancel" => return Ok(ElicitationOutcome::Cancelled),
        "accept" => {}
        other => {
            return Err(ElicitationError::InvalidResponse(format!(
                "unknown action '{other}'"
            )));
        }
    }
    let Some(schema) = schema else {
        return Ok(ElicitationOutcome::Accepted(Map::new()));
    };
    let content = result
        .get("content")
        .and_then(Value::as_object)
        .ok_or_else(|| ElicitationError::InvalidResponse("accept without content object".into()))?;
    for key in content.keys() {
        if !schema.fields.iter().any(|f| &f.name == key) {
            return Err(ElicitationError::InvalidResponse(format!(
                "unexpected field '{key}'"
            )));
        }
    }
    for f in &schema.fields {
        let Some(v) = content.get(&f.name) else {
            if f.required {
                return Err(ElicitationError::InvalidResponse(format!(
                    "missing required field '{}'",
                    f.name
                )));
            }
            continue;
        };
        let bad =
            |why: &str| ElicitationError::InvalidResponse(format!("field '{}' {why}", f.name));
        match &f.kind {
            ElicitationFieldKind::String {
                min_length,
                max_length,
            } => {
                let s = v.as_str().ok_or_else(|| bad("must be a string"))?;
                let n = s.chars().count() as u64;
                if min_length.is_some_and(|m| n < m) || max_length.is_some_and(|m| n > m) {
                    return Err(bad("violates length bounds"));
                }
            }
            ElicitationFieldKind::Number { minimum, maximum } => {
                let n = v.as_f64().ok_or_else(|| bad("must be a number"))?;
                if minimum.is_some_and(|m| n < m) || maximum.is_some_and(|m| n > m) {
                    return Err(bad("out of range"));
                }
            }
            ElicitationFieldKind::Integer { minimum, maximum } => {
                let n = v.as_i64().ok_or_else(|| bad("must be an integer"))?;
                if minimum.is_some_and(|m| n < m) || maximum.is_some_and(|m| n > m) {
                    return Err(bad("out of range"));
                }
            }
            ElicitationFieldKind::Boolean { .. } => {
                v.as_bool().ok_or_else(|| bad("must be a boolean"))?;
            }
            ElicitationFieldKind::Enum { values } => {
                let s = v.as_str().ok_or_else(|| bad("must be a string"))?;
                if !values.iter().any(|x| x == s) {
                    return Err(bad("is not an allowed value"));
                }
            }
        }
    }
    Ok(ElicitationOutcome::Accepted(content.clone()))
}

#[cfg(test)]
mod wave3_schema_tests {
    use super::*;

    #[test]
    fn phone_glimpse_and_privacy_curtain_schemas_are_valid() {
        let glimpse = phone_glimpse_schema();
        assert_eq!(glimpse["type"], "object");
        assert!(glimpse["properties"]["mode"]["enum"].is_array());
        assert!(glimpse["properties"]["privacy_redact"].is_object());
        assert!(glimpse["properties"]["fence_untrusted"].is_object());

        let curtain = privacy_curtain_schema();
        assert_eq!(curtain["type"], "object");
        assert!(curtain["properties"]["action"]["enum"].is_array());
        assert!(curtain["properties"]["mask_style"]["enum"].is_array());
    }

    #[test]
    fn sep_1865_tool_meta_binds_observe_and_canvas_to_live_mirror() {
        let defs = build_tool_definitions(false);
        let obs = defs.iter().find(|d| d.name == "phone_observe").unwrap();
        let obs_json = tool_definition_to_json(obs);
        assert_eq!(
            obs_json["_meta"]["ui"]["resourceUri"],
            crate::workflows::LIVE_MIRROR_RESOURCE_URI
        );

        let canvas = defs.iter().find(|d| d.name == "phone_canvas").unwrap();
        let canvas_json = tool_definition_to_json(canvas);
        assert_eq!(
            canvas_json["_meta"]["ui"]["resourceUri"],
            crate::workflows::LIVE_MIRROR_RESOURCE_URI
        );

        let status = defs.iter().find(|d| d.name == "phone_status").unwrap();
        let status_json = tool_definition_to_json(status);
        assert!(status_json.get("_meta").is_none());
    }

    #[test]
    fn elicitation_form_and_url_builders_and_parsers_enforce_safety() {
        let caps = ClientElicitationCaps::from_client_capabilities(&json!({"elicitation": {}}));
        assert!(caps.form && !caps.url);

        let confirm = ElicitationSchema::confirmation();
        let req = build_form_elicitation_request(json!("e1"), "Confirm transfer?", &confirm, caps)
            .unwrap();
        assert_eq!(req["method"], "elicitation/create");
        assert_eq!(req["params"]["mode"], "form");
        assert_eq!(req["params"]["requestedSchema"]["required"][0], "confirm");

        let ask = ElicitationSchema::ask_human("Which item should be selected?");
        assert!(build_form_elicitation_request(json!("e2"), "Choose", &ask, caps).is_ok());

        // Sensitive fields are strictly refused in form mode
        for forbidden in ["pin", "otp_code", "user_passcode", "api_token", "cvv"] {
            let s = ElicitationSchema {
                fields: vec![ElicitationField {
                    name: forbidden.into(),
                    title: None,
                    description: None,
                    required: true,
                    kind: ElicitationFieldKind::String {
                        min_length: None,
                        max_length: None,
                    },
                }],
            };
            assert!(
                matches!(s.validate(), Err(ElicitationError::SensitiveField(_))),
                "expected sensitive field refusal for {forbidden}"
            );
        }

        // URL mode accepts https and loopback http only
        let full_caps = ClientElicitationCaps {
            form: true,
            url: true,
        };
        assert!(
            build_url_elicitation_request(
                json!("u1"),
                "Approve on host",
                "http://127.0.0.1:8787/approve",
                "el-1",
                full_caps
            )
            .is_ok()
        );
        assert!(
            build_url_elicitation_request(
                json!("u2"),
                "External",
                "http://example.com/auth",
                "el-2",
                full_caps
            )
            .is_err()
        );
        assert!(
            build_url_elicitation_request(
                json!("u3"),
                "Script",
                "javascript:void(0)",
                "el-3",
                full_caps
            )
            .is_err()
        );

        // Response validation
        let accepted = parse_elicitation_result(
            Some(&confirm),
            &json!({"action": "accept", "content": {"confirm": true, "note": "approved"}}),
        )
        .unwrap();
        assert!(accepted.is_confirmed());
        assert_eq!(
            parse_elicitation_result(Some(&confirm), &json!({"action": "decline"})).unwrap(),
            ElicitationOutcome::Declined
        );
        assert_eq!(
            parse_elicitation_result(Some(&confirm), &json!({"action": "cancel"})).unwrap(),
            ElicitationOutcome::Cancelled
        );
        assert!(
            parse_elicitation_result(
                Some(&confirm),
                &json!({"action": "accept", "content": {"confirm": "yes"}})
            )
            .is_err()
        );
    }

    #[test]
    fn wave4_code_and_repl_profiles_parse_and_validate_strictly() {
        assert_eq!(ToolProfile::parse("code").unwrap(), ToolProfile::Code);
        assert_eq!(ToolProfile::parse("2").unwrap(), ToolProfile::Code);
        assert_eq!(ToolProfile::parse("codemode").unwrap(), ToolProfile::Code);
        assert_eq!(ToolProfile::parse("repl").unwrap(), ToolProfile::Repl);
        assert_eq!(ToolProfile::parse("1").unwrap(), ToolProfile::Repl);
        assert_eq!(ToolProfile::Code.as_str(), "code");
        assert_eq!(ToolProfile::Repl.as_str(), "repl");

        let code_tools = build_code_tool_definitions(true);
        assert_eq!(code_tools.len(), 2);
        let code_names: Vec<&str> = code_tools.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(code_names, vec!["phone_repl", "phone_help"]);

        let repl_tools = build_repl_tool_definitions(true);
        assert_eq!(repl_tools.len(), 1);
        assert_eq!(repl_tools[0].name, "phone_repl");

        for tp in [ToolProfile::Code, ToolProfile::Repl] {
            for sp in [
                crate::schema_compat::SchemaProfile::StrictMcp,
                crate::schema_compat::SchemaProfile::Gemini,
                crate::schema_compat::SchemaProfile::OpenAi,
                crate::schema_compat::SchemaProfile::OpenAiStrict,
                crate::schema_compat::SchemaProfile::AnthropicStrict,
                crate::schema_compat::SchemaProfile::OpenApi,
            ] {
                let catalog = build_tool_definitions_for_profiles(true, sp, tp);
                let expected = if tp == ToolProfile::Code { 2 } else { 1 };
                assert_eq!(
                    catalog.len(),
                    expected,
                    "schema profile {sp:?} must keep all tools for {tp:?}"
                );
                let violations = crate::schema_compat::validate_catalog(&catalog, sp);
                assert!(
                    violations.is_empty(),
                    "violations for {tp:?}/{sp:?}: {violations:?}"
                );
            }
            // DeepSeekStrict withholds tools with optional properties; any accepted tools must stay valid.
            let ds_catalog = build_tool_definitions_for_profiles(
                true,
                crate::schema_compat::SchemaProfile::DeepSeekStrict,
                tp,
            );
            assert!(
                crate::schema_compat::validate_catalog(
                    &ds_catalog,
                    crate::schema_compat::SchemaProfile::DeepSeekStrict,
                )
                .is_empty()
            );
        }
    }
}

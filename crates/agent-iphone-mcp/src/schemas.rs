//! Compile-time MCP tool input schemas (`serde` + `schemars`) for the `phone_*` tool suite.
//!
//! Matches `src/agent_iphone/mcp_server.py::build_tool_schemas` 1:1.

use std::collections::HashMap;

use schemars::{JsonSchema, schema_for};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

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
    pub operation: Option<String>,
    pub owner: Option<String>,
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
    /// Maximum image edge in pixels for the returned/saved screenshot (default: `1280`).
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
    /// Multi-point waypoint list (`[[x, y], ...]` or `[{"x": ..., "y": ...}]`) for continuous `action="stroke"` drawing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub points: Option<Vec<Value>>,
    /// Batched HID drawing timeline for `action="strokes"` executed on a single persistent HID stream (up to 1024 steps): accepts polylines (`{"points": [[x,y],...], "duration": 0.2, "steps": 24, "after_ms": 20}`), inline fast taps (`{"tap": [x,y], "hold_ms": 40, "after_ms": 45}`), solid filled dots (`{"dot": [x,y], "radius": 5}`), and inline sleeps (`{"sleep_ms": 350}`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strokes: Option<Vec<Value>>,
    /// W3C SVG path `d` string (`M/L/H/V/C/S/Q/T/A/Z`) flattened and drawn as batched strokes for `action="svg_path"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub svg_path: Option<String>,
    /// Pause between consecutive strokes in milliseconds for `action="strokes"` / `action="svg_path"` (default: `20`, max: `2000`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gap_ms: Option<u64>,
    /// Optional target bounding-box width for `action="svg_path"` (aspect-preserving fit with `x`, `y`, `height`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<f64>,
    /// Optional target bounding-box height for `action="svg_path"` (aspect-preserving fit with `x`, `y`, `width`).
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
    pub environment: Option<HashMap<String, String>>,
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
    /// Optional single-use out-of-band human `ApprovalCard` ID authorizing a risky action.
    pub approval_card_id: Option<String>,
    /// Target normalized ratio (`0.0..=1.0`) for closed-loop `action="slider"` drags (`0.5%` convergence tolerance).
    pub target_ratio: Option<f64>,
    /// Target web or custom-scheme URL/deep-link for `action="open_url"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uri: Option<String>,
    /// Local `.ipa`/`.app`/`.apk` package path for `action="install_app"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_path: Option<String>,
    /// Whether `action="install_app"` should upgrade an existing installation (default: `true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upgrade: Option<bool>,
    /// Simulated GPS latitude (`-90.0..=90.0`) for `action="set_location"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latitude: Option<f64>,
    /// Simulated GPS longitude (`-180.0..=180.0`) for `action="set_location"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub longitude: Option<f64>,
    /// Target UI appearance (`"light"` or `"dark"`) for `action="set_appearance"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub appearance: Option<String>,
    /// Optional BCP-47 locale override (e.g. `"ko_KR"`, `"en_US"`) for `action="launch_app"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub locale: Option<String>,
    /// Native accessibility action for `action="ax_action"` (`activate`, `increment`, `decrement`, `scroll_to_visible`, `show_menu`, `magic_tap`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ax_action: Option<String>,
    /// Preferred alert button class for `action="handle_alert"` (`cancel` default, `accept`, or explicit `label`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefer: Option<String>,
    /// Local PNG/JPEG image file path for `action="clipboard_set"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_path: Option<String>,
    /// Optional target device UDID/serial for multi-device concurrent fleet routing.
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

/// Tool surface profile: full (30 tools) or compact (5 multiplexed tools).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolProfile {
    #[default]
    Full,
    Compact,
}

impl ToolProfile {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "full" | "default" => Ok(Self::Full),
            "compact" | "5" | "minimal" => Ok(Self::Compact),
            other => Err(format!(
                "Unsupported tool profile {other:?}; expected 'full' or 'compact'"
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Compact => "compact",
        }
    }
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
    /// Multi-point waypoint list (`[[x, y], ...]` or `[{"x": ..., "y": ...}]`) for continuous `action="stroke"` drawing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub points: Option<Vec<Value>>,
    /// Batched HID drawing timeline for `action="strokes"` executed on a single persistent HID stream (up to 1024 steps): accepts polylines (`{"points": [[x,y],...], "duration": 0.2, "steps": 24, "after_ms": 20}`), inline fast taps (`{"tap": [x,y], "hold_ms": 40, "after_ms": 45}`), solid filled dots (`{"dot": [x,y], "radius": 5}`), and inline sleeps (`{"sleep_ms": 350}`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strokes: Option<Vec<Value>>,
    /// W3C SVG path `d` string (`M/L/H/V/C/S/Q/T/A/Z`) flattened and drawn as batched strokes for `action="svg_path"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub svg_path: Option<String>,
    /// Pause between consecutive strokes in milliseconds for `action="strokes"` / `action="svg_path"` (default: `20`, max: `2000`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gap_ms: Option<u64>,
    /// Optional target bounding-box width for `action="svg_path"` (aspect-preserving fit with `x`, `y`, `height`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<f64>,
    /// Optional target bounding-box height for `action="svg_path"` (aspect-preserving fit with `x`, `y`, `width`).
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
    /// Ordered step objects array for `action="batch"`, or interpolation step count for swipe/drag.
    pub steps: Option<Value>,
    pub hold: Option<f64>,
    pub confirm_risky: Option<bool>,
    pub scale: Option<f64>,
    pub rotate_deg: Option<f64>,
    pub until: Option<Value>,
    pub max_steps: Option<usize>,
    pub arguments: Option<Vec<String>>,
    pub environment: Option<HashMap<String, String>>,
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
    /// Optional single-use out-of-band human `ApprovalCard` ID authorizing a risky action.
    pub approval_card_id: Option<String>,
    /// Target normalized ratio (`0.0..=1.0`) for closed-loop `action="slider"` drags (`0.5%` convergence tolerance).
    pub target_ratio: Option<f64>,
    /// Target web or custom-scheme URL/deep-link for `action="open_url"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uri: Option<String>,
    /// Local path for `action="install_app"`, `action="push"`, or `action="pull"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_path: Option<String>,
    /// Whether `action="install_app"` should upgrade an existing installation (default: `true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upgrade: Option<bool>,
    /// Simulated GPS latitude (`-90.0..=90.0`) for `action="set_location"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latitude: Option<f64>,
    /// Simulated GPS longitude (`-180.0..=180.0`) for `action="set_location"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub longitude: Option<f64>,
    /// Target UI appearance (`"light"` or `"dark"`) for `action="set_appearance"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub appearance: Option<String>,
    /// Optional BCP-47 locale override (e.g. `"ko_KR"`, `"en_US"`) for `action="launch_app"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub locale: Option<String>,
    /// Native accessibility action for `action="ax_action"` (`activate`, `increment`, `decrement`, `scroll_to_visible`, `show_menu`, `magic_tap`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ax_action: Option<String>,
    /// Preferred alert button class for `action="handle_alert"` (`cancel` default, `accept`, or explicit `label`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefer: Option<String>,
    /// Local PNG/JPEG image file path for `action="clipboard_set"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_path: Option<String>,
    /// Opaque secret handle URI (e.g. `env://MY_PIN`, `memory://APP_PIN`) for `action="fill_secret"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub handle: Option<String>,
    /// Remote file path for `action="push"` or `action="pull"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote_path: Option<String>,
    /// CoreDevice file domain for `action="push"` or `action="pull"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub domain: Option<String>,
    /// Transport override (`"coredevice"` or `"afc"`) for `action="push"` or `action="pull"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transport: Option<String>,
    /// Overwrite local destination file when `action="pull"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overwrite: Option<bool>,
    /// List remote directory entries without downloading when `action="pull"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub list_only: Option<bool>,
    /// DND/Focus sub-operation (`"status"`, `"on"`, `"off"`, `"toggle"`) when `action="dnd"` (default: `"status"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dnd_action: Option<String>,
    /// Optional Focus mode name when `action="dnd"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focus: Option<String>,
    /// Optional Focus control name when `action="dnd"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub control: Option<String>,
    /// Template substitution args object when `action="batch"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub args: Option<Map<String, Value>>,
    /// Stop batch execution on first error (default: `true`) when `action="batch"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_on_error: Option<bool>,
    /// Optional Maestro YAML/JSON flow string when `action="batch"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flow_yaml: Option<String>,
    /// Optional `MacroRecording` JSON object when `action="batch"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub macro_recording: Option<Value>,
    /// Append AX elements list at end when `action="batch"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub list_elements_at_end: Option<bool>,
    /// Optional target device UDID/serial for multi-device concurrent fleet routing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udid: Option<String>,
}

/// Preserve canonical JSON Schema (`format`, `additionalProperties`, nullable `type`/`anyOf`)
/// while inlining local `#/definitions/` references (preserving referring `description`) and
/// ensuring boolean schemas / array items always carry concrete object types.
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

    for combiner in ["anyOf", "oneOf", "allOf"] {
        if let Some(arr) = obj.get_mut(combiner).and_then(Value::as_array_mut) {
            for item in arr.iter_mut() {
                inline_canonical_schema_node(item, defs, depth + 1);
            }
        }
    }

    if let Some(props) = obj.get_mut("properties").and_then(Value::as_object_mut) {
        for (_, v) in props.iter_mut() {
            inline_canonical_schema_node(v, defs, depth + 1);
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
    val
}

/// Canonical un-normalized `phone_*` MCP tool definitions (profile-specific stripping is
/// applied by [`crate::schema_compat::normalize_schema_for_profile`]).
fn build_raw_tool_definitions(control_enabled: bool) -> Vec<McpToolDefinition> {
    let control_note = if control_enabled {
        "Control is ENABLED for this session."
    } else {
        "Control is DISABLED (read-only mode); pass --allow-control to enable."
    };

    vec![
        McpToolDefinition {
            name: "phone_devices".into(),
            description: "List available iOS devices discovered via usbmux (USB), tunneld, saved Wi-Fi userspace tunnel, or optional live LAN multicast mDNS (`include_mdns=true`).".into(),
            input_schema: schema_json::<DevicesParams>(),
        },
        McpToolDefinition {
            name: "phone_capabilities".into(),
            description: "Inspect supported features on this Rust CoreDevice bridge (v0.4.0 AetherUI / AetherUI-Omega ONNX UI detector, Apple Vision/Tesseract/ONNX OCR, HID, RemoteAX, stale-screen guard, control_enabled).".into(),
            input_schema: schema_json::<SessionOnlyParams>(),
        },
        McpToolDefinition {
            name: "phone_status".into(),
            description: "Inspect the connected iPhone's status, UDID, iOS version, screen dimensions, lock state (iOS 27.3 safe), last observation_id, and whether control is enabled.".into(),
            input_schema: schema_json::<SessionOnlyParams>(),
        },
        McpToolDefinition {
            name: "phone_control_lock".into(),
            description: "Inspect, acquire, release, or wait for exclusive device control. Acquire engages non-intrusive 12s screen keep-awake; operation='wait' waits event-driven with FIFO handoff (optional auto_acquire=true); proactive release sleeps DisplayService/virtual HID while keeping screen keep-awake unless end_keep_awake=true.".into(),
            input_schema: schema_json::<ControlLockParams>(),
        },
        McpToolDefinition {
            name: "phone_apps".into(),
            description: "List installed applications on the iPhone (bundle_id, name, version). Read-only; optionally filter by substring query.".into(),
            input_schema: schema_json::<AppsParams>(),
        },
        McpToolDefinition {
            name: "phone_icons".into(),
            description: "List the home-screen layout (page, slot, type, bundle_id, name; widgets and folder children included) from SpringBoard.".into(),
            input_schema: schema_json::<SessionOnlyParams>(),
        },
        McpToolDefinition {
            name: "phone_ax".into(),
            description: "Walk focused accessibility elements of the foreground app over remoteAXService (DTX).".into(),
            input_schema: schema_json::<AxParams>(),
        },
        McpToolDefinition {
            name: "phone_push".into(),
            description: "Upload one local file into the iPhone's CoreDevice file-service domain or USB AFC. Mutating action: requires --allow-control.".into(),
            input_schema: schema_json::<PushParams>(),
        },
        McpToolDefinition {
            name: "phone_pull".into(),
            description: "Download one file from the iPhone's CoreDevice file-service domain or USB AFC to a local path, or list directory entries (`list_only=true` / `house_arrest`). Read-only.".into(),
            input_schema: schema_json::<PullParams>(),
        },
        McpToolDefinition {
            name: "phone_observe".into(),
            description: "Capture the current iPhone screen as PNG and extract clickable @e1..@eN elements via v0.4.0 AetherUI / AetherUI-Omega ONNX UI detector, RemoteAX, and Apple Vision / ONNX / Tesseract OCR (`elements_mode`: auto, ax, hybrid, vision, ocr, none). Each element returns `ref`, `role`, `label`, `value` (including toggle switch `\"on\"`/`\"off\"` states and paired labels), `bounds`, `center`, `coord_source` (`\"tree\"`|`\"pixels\"`), and top-level `elements_engine`, with optional Cobalt #3A5CFF Set-of-Mark badges and compact inline JPEG/PNG.".into(),
            input_schema: schema_json::<ObserveParams>(),
        },
        McpToolDefinition {
            name: "phone_act".into(),
            description: format!("Perform an input action on the iPhone via CoreDevice HID ({control_note}) Supports tap, double_tap, long_press, fill, swipe, drag, stroke (continuous multi-point polyline drawing), slider, type_text, press_key, press_button, home, rotate, launch_app (with optional locale), terminate_app, ax_press, pinch, scroll, webview_eval, open_url, install_app, uninstall_app, set_location, clear_location, set_appearance."),
            input_schema: schema_json::<ActParams>(),
        },
        McpToolDefinition {
            name: "phone_batch".into(),
            description: format!("Execute a sequence of actions/sleeps/observes inside ONE session ({control_note}) with {{{{arg}}}} template expansion, OR run a declarative Maestro YAML/JSON flow (`flow_yaml`), replay a `macro_recording` with LLM divergence handoff, run bounded autonomous BFS UI exploration (`explore=true`), or run the autonomous VLM sub-agent pilot (`pilot_goal` with `pilot_provider`/`pilot_model`/`pilot_api_key_handle`)."),
            input_schema: schema_json::<BatchParams>(),
        },
        McpToolDefinition {
            name: "phone_pause".into(),
            description: "Release virtual HID so the human owner can safely type on the iPhone (without latching a persistent lock; persistent halts require `agent-iphone stop`).".into(),
            input_schema: schema_json::<PauseParams>(),
        },
        McpToolDefinition {
            name: "phone_wait".into(),
            description: "Poll phone_observe until a postcondition matches (text appears, text disappears, or screen changes) or timeout expires.".into(),
            input_schema: schema_json::<WaitParams>(),
        },
        McpToolDefinition {
            name: "phone_wait_auth".into(),
            description: "Release virtual HID (restoring the iOS software keyboard for human typing) and block until Face ID / PIN / manual auth completes.".into(),
            input_schema: schema_json::<WaitAuthParams>(),
        },
        McpToolDefinition {
            name: "phone_wait_ready".into(),
            description: "Wait without taking screenshots until the iPhone is ready for control: control_lock free (event-driven), device unlocked, not paused, and any specified gone_bundle_id/gone_app has exited. Optionally atomically acquire control_lock when ready.".into(),
            input_schema: schema_json::<WaitReadyParams>(),
        },
        McpToolDefinition {
            name: "phone_doctor".into(),
            description: "Run local workstation diagnostics and optional iPhone device readiness checks (pairing, Developer Mode, zero-config Cryptex DDI auto-mount & inspection via `install_ddi=true` and optional `ddi_dir`, v0.4.0 AetherUI / AetherUI-Omega vision detector readiness in `checks.ocr` and `checks.vision_detector`, AX tree, Wi-Fi).".into(),
            input_schema: schema_json::<DoctorParams>(),
        },
        McpToolDefinition {
            name: "phone_read".into(),
            description: "Read the iPhone's full accessibility tree over remoteAXService with exact logical-point frames (id, role, label, value, identifier, frame, traits, enabled, focused). Set `fallback=\"vision\"` (or `\"auto\"`/`\"ocr\"`) to seamlessly fall back to Vision/OCR element extraction on canvas/Metal apps where RemoteAX is unavailable.".into(),
            input_schema: schema_json::<ReadParams>(),
        },
        McpToolDefinition {
            name: "phone_find".into(),
            description: "Find accessibility-tree elements matching a selector (e.g. 'General', 'label~=\"Wi\" role=button', or selector object).".into(),
            input_schema: schema_json::<FindParams>(),
        },
        McpToolDefinition {
            name: "phone_syslog".into(),
            description: "Capture and incrementally read the iPhone's system log (ring buffer with seq cursor and app/process/pid/level/grep filters).".into(),
            input_schema: schema_json::<SyslogParams>(),
        },
        McpToolDefinition {
            name: "phone_record".into(),
            description: "Record the iPhone screen directly to an HEVC MP4 file without ffmpeg (start, stop, status).".into(),
            input_schema: schema_json::<RecordParams>(),
        },
        McpToolDefinition {
            name: "phone_script".into(),
            description: format!("Run an embedded QuickJS Code Mode automation script or saved script in one call ({control_note})"),
            input_schema: schema_json::<ScriptParams>(),
        },
        McpToolDefinition {
            name: "phone_dnd".into(),
            description: format!("Inspect iPhone Do Not Disturb / Focus status (`action=\"status\"` reports honest `supported: false, applied_to_device: false`; mutating actions return `DND_DEVICE_UNSUPPORTED` because iOS CoreDevice exposes no Focus/DND mutation service; {control_note})"),
            input_schema: schema_json::<DndParams>(),
        },
        McpToolDefinition {
            name: "phone_connect".into(),
            description: "Verify a direct Wi-Fi IP or Tailscale WAN `tailnet_ip` against a paired iPhone and save it persistently, list/remove saved device addresses, or run action='pair' over USB to cache remote_<UDID>.plist.".into(),
            input_schema: schema_json::<ConnectParams>(),
        },
        McpToolDefinition {
            name: "phone_diagnose".into(),
            description: "Collect a self-contained, secret-redacted diagnostic report JSON inside the private runtime directory, with optional `pcapd` network traffic capture (`capture_traffic_secs`), Wi-Fi HTTPS MITM proxy control (`mitm_action=start|stop|status|exchanges|export_ca`), structured Live Activities (`include_live_activities=true`), rich read-only WebView inspection (`webview_mode=list|dom|console|network`), remote directory listing (`list_files_domain`/`list_files_path`), and bounded `ScreenHistory` (`include_screen_history=true`).".into(),
            input_schema: schema_json::<DiagnoseParams>(),
        },
        McpToolDefinition {
            name: "phone_crashes".into(),
            description: "List and summarize iOS crash reports (.ips/.crash) from the connected device with optional process and limit filters.".into(),
            input_schema: schema_json::<CrashesParams>(),
        },
        McpToolDefinition {
            name: "phone_fill_secret".into(),
            description: format!("Zero-touch secret injection via an opaque handle URI (e.g. env://APP_PIN); raw secret values are never passed in tool arguments ({control_note})"),
            input_schema: schema_json::<FillSecretParams>(),
        },
        McpToolDefinition {
            name: "phone_manage_workflows".into(),
            description: "List, enable, disable, or set active MCP tool workflow groups (core, input, vision, safety, diagnostics, audio) and trigger notifications/tools/list_changed.".into(),
            input_schema: schema_json::<ManageWorkflowsParams>(),
        },
        McpToolDefinition {
            name: "phone_audio".into(),
            description: "Capture live CoreDevice iPhone system audio (`capture`, `capture_and_transcribe`) or inspect/transcribe a local WAV inside the runtime directory using a -50 dB RMS silence gate and local whisper.cpp CLI (`status`, `check_silence`, `transcribe`).".into(),
            input_schema: schema_json::<AudioParams>(),
        },
        McpToolDefinition {
            name: "phone_canvas".into(),
            description: format!(
                "Multi-device `--canvas` orchestrator (`agent-canvas/v1`): `op=\"observe\"` captures N devices concurrently into one auto-tiled composite PNG + unified namespaced element tree (`ios:<udid>:e1`, `iphone:e1`, `android:<serial>:e2`) with per-device timeout isolation; `op=\"act\"` dispatches concurrent multi-device actions ({control_note}); `op=\"status\"` inspects fleet locks/taint/quarantine/estop."
            ),
            input_schema: schema_json::<CanvasParams>(),
        },
    ]
}

fn build_raw_compact_tool_definitions(control_enabled: bool) -> Vec<McpToolDefinition> {
    let control_note = if control_enabled {
        "Control is ENABLED for this session."
    } else {
        "Control is DISABLED (read-only mode); pass --allow-control to enable."
    };

    vec![
        McpToolDefinition {
            name: "phone_describe".into(),
            description: "Read-only device/UI inspection multiplexed by `op`: devices, capabilities, status, apps, icons, ax, read, find, crashes, doctor, diagnose, syslog, webview (list/dom/console/network), files/ls, traffic, history, appearance, location_scenarios, live_activities, mitm/mitm_proxy (read-only status/exchanges).".into(),
            input_schema: schema_json::<CompactDescribeParams>(),
        },
        McpToolDefinition {
            name: "phone_observe".into(),
            description: "Capture the current iPhone screen as PNG and extract clickable @e1..@eN elements via v0.4.0 AetherUI / AetherUI-Omega ONNX UI detector, RemoteAX, and OCR (`elements_mode`: auto, ax, hybrid, vision, ocr, none). Elements return `ref`, `role`, `label`, `value` (including toggle switch `\"on\"`/`\"off\"` states), `bounds`, `center`, `coord_source`, and `elements_engine`, with optional Cobalt #3A5CFF Set-of-Mark badges and inline image.".into(),
            input_schema: schema_json::<ObserveParams>(),
        },
        McpToolDefinition {
            name: "phone_act".into(),
            description: format!("Perform an input/mutation action on the iPhone ({control_note}) Supports tap, fill, swipe, stroke, strokes, svg_path, slider, type_text, press_key, press_button, home, launch_app (with locale), terminate_app, open_url, install_app, uninstall_app, set_location, clear_location, set_appearance, webview_eval, batch, fill_secret (via handle URI), push, pull, dnd."),
            input_schema: schema_json::<CompactActParams>(),
        },
        McpToolDefinition {
            name: "phone_eval".into(),
            description: format!("Run an embedded QuickJS Code Mode automation script or saved script in one call ({control_note})"),
            input_schema: schema_json::<ScriptParams>(),
        },
        McpToolDefinition {
            name: "phone_control".into(),
            description: "Coordinate device lifecycle & synchronization multiplexed by `op`: lock, pause, wait, wait_auth, wait_ready, connect, record, estop, flow, explore, pilot, mitm/mitm_proxy.".into(),
            input_schema: schema_json::<CompactControlParams>(),
        },
    ]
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

/// Build tool definitions normalized for a specific [`crate::SchemaProfile`] (full profile).
pub fn build_tool_definitions_for_profile(
    control_enabled: bool,
    profile: crate::schema_compat::SchemaProfile,
) -> Vec<McpToolDefinition> {
    build_tool_definitions_for_profiles(control_enabled, profile, ToolProfile::Full)
}

/// Build tool definitions for both a [`crate::SchemaProfile`] and a [`ToolProfile`] (`full` or `compact`).
pub fn build_tool_definitions_for_profiles(
    control_enabled: bool,
    schema_profile: crate::schema_compat::SchemaProfile,
    tool_profile: ToolProfile,
) -> Vec<McpToolDefinition> {
    let base = match tool_profile {
        ToolProfile::Full => build_raw_tool_definitions(control_enabled),
        ToolProfile::Compact => build_raw_compact_tool_definitions(control_enabled),
    };
    base.into_iter()
        .map(|mut tool| {
            tool.input_schema = crate::schema_compat::normalize_schema_for_profile(
                &tool.input_schema,
                schema_profile,
            );
            tool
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

//! High-level embeddable SoT `PhoneClient` service layer.
//!
//! Platform-neutral orchestration over `Arc<dyn PhoneBackend>` that powers:
//! - External Rust host embedders
//! - MCP stdio server (`agent-iphone-mcp`)
//! - CLI & IPC daemon (`agent-iphone`)
//! - Embedded QuickJS Code Mode (`scripting.rs`)

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use agent_iphone_protocol::{
    ActiveAlertInfo, AlertButtonKind, AppInfoEntry, AxAction, AxElement, AxScreen,
    ClipboardContent, ConnectionConfig, DEFAULT_INPUT_READBACK_TIMEOUT, DEFAULT_TAP_HOLD_SECS,
    DarwinPushEvent, DdiMountMechanism, DeviceClass, DiscoveredDevice, FileDomain, FileTransport,
    HardwareButton, IconEntry, InputOutcome, InputWarning, InputWarningCode, IosOsVersion,
    LiveActivityInfo, LoopbackVpnDescriptor, MAX_TAP_HOLD_SECS, MAX_TRAFFIC_CAPTURE_PACKETS,
    MitmCertificateAuthority, MitmProxyConfig, MitmProxyHandle, MitmTrafficProxy, RowAnchorRef,
    SavedWifiEndpoint, SignIpaOptions, SigningIdentity, SliderConfig, SliderController,
    SliderOrientation, SliderStepAction, SyslogFilter, TransportStrategy, classify_lock_from_ax,
    ddi::{
        discover_personalized_ddi_assets, ensure_auto_ddi_bundle_for_build,
        is_cryptex1_build_manifest,
    },
    detect_active_alert, detect_allow_paste_popup, evaluate_value_change, find_mounted_ddi_cryptex,
    inspect_remote_pairing_dirs, is_smart_insert_space_diff, list_saved_wifi_endpoints,
    normalize_formatted_value, pair_remote_over_usb, parse_ax_slider_ratio, primary_pairing_dir,
    remove_wifi_endpoint, resign_ipa_with_identity, resolve_row_anchor, resolve_url_target_app,
    sanitize_tap_hold_secs, save_wifi_endpoint, strip_ios_smart_insert_space,
    transcode_dynamic_rtp_to_wav_0600, validate_url, verify_wifi_endpoint,
};
use agent_iphone_vision::{
    AppleVisionEngine, Bounds, CoordinateSpace, DEFAULT_INLINE_IMAGE_FORMAT,
    DEFAULT_INLINE_IMAGE_MAX_DIM, DEFAULT_INLINE_IMAGE_QUALITY, DEFAULT_WAIT_AUTH_IGNORE_TOP_RATIO,
    DEFAULT_WAIT_AUTH_SETTLE, DEFAULT_WAIT_AUTH_THRESHOLD, DEFAULT_WAIT_STABLE_IGNORE_TOP_RATIO,
    DEFAULT_WAIT_STABLE_POLL_INTERVAL, DEFAULT_WAIT_STABLE_SETTLE, DEFAULT_WAIT_STABLE_THRESHOLD,
    DEFAULT_WAIT_STABLE_TIMEOUT, ElementsMode, InlineImageBlock, ObservationDiff,
    ObservationGeometry, ObservationRecord, OcrEngine, OcrOptions, ScreenGeometry, UiElement,
    active_ocr_engine_name,
    budget::{
        MAX_RAW_SCREENSHOT_BYTES, ScreenshotBudgetConfig, ScreenshotFormat, enforce_image_budget,
    },
    compute_visual_diff, crop_region, decode_rgb, detect_incoming_call, detect_tesseract_info,
    detect_top_push_banner, detect_vision_info, diff_observations, draw_coordinate_grid_rgba,
    draw_som_markup_rgba, extract_elements,
    fusion::{FusionOptions, fuse_ax_and_ocr},
    is_high_bit_depth_image, make_observation_id, ocr_degraded_warning, ocr_unavailable_hint,
    otp_redact::{
        OtpRedactionConfig, contains_otp_keyword, detect_otp_elements, redact_otp_boxes_in_rgb,
        scrub_otp_text,
    },
    recover_bottom_tab_bar_slots, resolve_element_target, stabilize_element_refs,
    to_oriented_hid_point,
    wireframe::{WireframeConfig, detect_drm_blank_screen, render_ax_wireframe_rgba},
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tokio::sync::Mutex;
use tracing::debug;

use crate::anti_self_approval::{
    ACTIVE_AGENT_PIDS_FILENAME, verify_current_process_not_agent_descendant_in_dir,
    verify_not_agent_descendant_in_dir, verify_not_creator_lineage,
};
use crate::approval::{
    APPROVALS_FILENAME, ApprovalBroker, ApprovalCard, ApprovalDecisionKind, PasskeyAssertion,
};
use crate::backend::{IosCoreDeviceBackend, MockPhoneBackend, PhoneBackend, WdaHttpBackend};
use crate::control_lock::{
    AdmitOutcome, AutoAdmitRequest, ControlLock, ControlLockResponse, ControlLockWaitResponse,
    DEFAULT_WAIT_INTERVAL, DEFAULT_WAIT_TIMEOUT, LockEstopState, LockOpClass, LockPolicy,
    MAX_WAIT_TIMEOUT, ProcessIdentity, WaitLockOptions, process_start_ticks, resolve_runtime_dir,
};
use crate::driver::{DeviceDriver, PhoneBackendDriverAdapter};
use crate::error::{CoreError, CoreResult};
use crate::explorer::{ExploreOptions, ScreenFingerprint, ScreenHistory, UiExplorer};
use crate::fleet::DeviceFleetRouter;
use crate::flows::{FlowRunOptions, FlowRunner};
use crate::ipc::{OPERATOR_UID_ENV, PeerCredentials, RpcDispatcher};
use crate::journal::{
    ActionEffect, ExecutionJournal, SESSION_TAINT_FILENAME, TaintState, TaintTracker,
    classify_error_effect,
};
use crate::lifecycle::{
    DeviceLifecycleState, HardwareKillSwitch, IdleAction, IdleLifecycleConfig, ResumeToken,
    ResumeTokenStore, now_epoch_ms,
};
use crate::pilot::{PilotConfig, PilotOutcome, PilotProvider, UreqPilotModelClient, VlmPilot};
use crate::policy::{
    ControlPolicy, PAUSE_STATE_FILENAME, detect_hidden_secure_keypad, normalize_action_name,
    redact_json_for_logging,
};
use crate::push_approval::PushApprovalNotifier;
use crate::quarantine::HIDInputQuarantine;
use crate::secrets::{CompositeSecretProvider, FillSecretRequest, SecretProvider};
use crate::selector::{Selector, TextMatch, parse_selector, parse_selector_value, resolve_one};
use crate::steering::{STEERING_QUEUE_FILENAME, SteeringQueue, TakeoverObservationGuard};
use crate::trajectory::{
    StepRecordInput, TRAJECTORY_CALL_CONTEXT, TRAJECTORY_CALL_META, TrajectoryCallContext,
    TrajectoryCallMeta, TrajectoryCollector, TrajectoryConfig, TrajectoryStatus,
    current_call_context, image_dimensions_from_bytes, take_mcp_meta,
};
use crate::unlock::{
    CONFIRM_TIMEOUT, DIGIT_INTERVAL, POLL_INTERVAL, PROMPT_TIMEOUT, UnlockRequest, WAKE_PRESS_MS,
    WAKE_SETTLE, frame_centre, passcode_digits, passcode_keypad, shows_lock_ui,
    use_passcode_button,
};

/// Marker file written in `<runtime_dir>/active_display_stream.json` (`0600`) whenever a real
/// device backend holds an active `DisplayService` media stream / virtual HID gate, and removed
/// as soon as `sleep_hid_and_display` or `reset_display_stream` runs. If a process dies via
/// `SIGKILL` or panic while holding the stream, the next `PhoneClient` detects the dead PID and
/// automatically calls `reset_display_stream()` so iOS Camera/Face ID/software keyboard recover.
pub const ACTIVE_DISPLAY_STREAM_FILENAME: &str = "active_display_stream.json";

/// Bound of the read-only foreground settle verification when `launch_app` (`openApp`) ends
/// in an uncertain transport/timeout state (`#6349`). Never re-dispatches the launch.
pub const OPEN_APP_VERIFY_TIMEOUT: Duration = Duration::from_secs(8);
const OPEN_APP_VERIFY_POLL_INTERVAL: Duration = Duration::from_millis(250);

/// Bound of the lightweight daemon `status()` lock check on the single non-batch `Home`
/// escape path when the foreground app's AX tree is unresponsive (`#6367`).
pub const HOME_ESCAPE_LOCK_TIMEOUT: Duration = Duration::from_secs(3);

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ActiveDisplayStreamMarker {
    pid: u32,
    started_at_ms: u64,
}

fn is_stream_owner_pid_alive(pid: u32, started_at_ms: u64, now_ms: u64) -> bool {
    if pid <= 1 {
        return false;
    }
    #[cfg(target_os = "linux")]
    {
        let _ = (started_at_ms, now_ms);
        let Ok(raw) = std::fs::read_to_string(format!("/proc/{pid}/stat")) else {
            return false;
        };
        if let Some(close) = raw.rfind(')')
            && let Some(state_ch) = raw
                .get(close + 1..)
                .and_then(|s| s.trim_start().chars().next())
        {
            return !matches!(state_ch, 'Z' | 'X' | 'x');
        }
        true
    }
    #[cfg(target_os = "macos")]
    {
        let _ = (started_at_ms, now_ms);
        crate::anti_self_approval::read_process_comm(pid).is_some()
    }
    #[cfg(all(not(target_os = "linux"), not(target_os = "macos")))]
    {
        now_ms.saturating_sub(started_at_ms) < 5 * 60 * 1000
    }
}

/// Options for `PhoneClient::observe`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ObserveOptions {
    pub output_path: Option<String>,
    pub method: Option<String>,
    pub elements_mode: Option<String>,
    pub ocr_lang: Option<String>,
    pub max_dim: Option<u32>,
    pub region: Option<RegionCrop>,
    #[serde(default)]
    pub grid: bool,
    pub grid_step: Option<u32>,
    #[serde(default)]
    pub som: bool,
    #[serde(default)]
    pub include_diff: bool,
    #[serde(default)]
    pub point_coords: bool,
    #[serde(default = "default_true")]
    pub include_image: bool,
    pub image_format: Option<String>,
    pub image_quality: Option<u8>,
    #[serde(default)]
    pub wait_stable: bool,
    pub stable_timeout: Option<f64>,
    pub stable_settle: Option<f64>,
    pub stable_poll_interval: Option<f64>,
    pub stable_threshold: Option<f64>,
    #[serde(default)]
    pub skip_icon_detector: bool,
    pub session_key: Option<String>,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct RegionCrop {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Complete observation payload returned by `PhoneClient::observe`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhoneObservation {
    pub ok: bool,
    pub observation_id: String,
    pub timestamp: String,
    pub method: String,
    pub elements_engine: String,
    pub geometry: ObservationGeometry,
    pub elements: Vec<UiElement>,
    pub element_count: usize,
    pub screenshot_path: String,
    pub screenshot_sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub diff: Option<ObservationDiff>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inline_image: Option<InlineImageBlock>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub screen_moving: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ax_screenshot_skew_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_alert: Option<ActiveAlertInfo>,
}

/// Single step inside `action="strokes"` — supports continuous polylines (`[[x, y], ...]` or
/// `{ points, duration?, steps?, after_ms? }`), inline fast taps (`{ tap: [x, y], hold_ms?, after_ms? }`),
/// solid filled dots (`{ dot: [x, y], radius?, duration?, after_ms? }`), and inline sleeps (`{ sleep_ms }`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum StrokeSpec {
    Tap {
        tap: StrokePoint,
        #[serde(default)]
        hold_ms: Option<u64>,
        #[serde(default)]
        after_ms: Option<u64>,
    },
    Dot {
        dot: StrokePoint,
        #[serde(default)]
        radius: Option<f64>,
        #[serde(default)]
        duration: Option<f64>,
        #[serde(default)]
        after_ms: Option<u64>,
    },
    Sleep {
        sleep_ms: u64,
    },
    Points(Vec<StrokePoint>),
    Detailed {
        points: Vec<StrokePoint>,
        #[serde(default)]
        duration: Option<f64>,
        #[serde(default)]
        steps: Option<usize>,
        #[serde(default)]
        after_ms: Option<u64>,
    },
}

/// One 2D waypoint for `action="stroke"` (accepts either `[x, y]` or `{ "x": x, "y": y }`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum StrokePoint {
    Pair([f64; 2]),
    Obj { x: f64, y: f64 },
}

impl StrokePoint {
    pub const fn xy(self) -> (f64, f64) {
        match self {
            Self::Pair([x, y]) => (x, y),
            Self::Obj { x, y } => (x, y),
        }
    }
}

/// Platform-neutral input action request (matches `phone_act` 1:1).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PhoneAction {
    pub action: Option<String>,
    pub kind: Option<String>,
    pub selector: Option<Value>,
    #[serde(rename = "ref")]
    pub element_ref: Option<String>,
    pub label: Option<String>,
    pub labels: Option<Vec<String>>,
    #[serde(default)]
    pub exact: bool,
    pub identifier: Option<String>,
    pub role: Option<String>,
    pub observation_id: Option<String>,
    pub request_id: Option<String>,
    pub x: Option<f64>,
    pub y: Option<f64>,
    pub x2: Option<f64>,
    pub y2: Option<f64>,
    /// Multi-point waypoint list for `action="stroke"` (`[[x, y], ...]` or `[{"x": ..., "y": ...}]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub points: Option<Vec<StrokePoint>>,
    /// Batch of multi-point strokes for `action="strokes"` (each entry is a point list or `{ points, duration?, steps? }`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strokes: Option<Vec<StrokeSpec>>,
    /// SVG path `d="..."` string for `action="svg_path"` (flattened into continuous `strokes`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub svg_path: Option<String>,
    /// Release gap between consecutive strokes in milliseconds for `strokes`/`svg_path` (default 18 ms).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gap_ms: Option<u64>,
    /// Optional fit-box width for `svg_path` (combined with `x`, `y`, `height`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<f64>,
    /// Optional fit-box height for `svg_path` (combined with `x`, `y`, `width`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<f64>,
    pub coord_space: Option<String>,
    pub text: Option<String>,
    pub type_method: Option<String>,
    #[serde(default)]
    pub clear: bool,
    #[serde(default)]
    pub submit: bool,
    pub bundle_id: Option<String>,
    #[serde(default)]
    pub kill_existing: bool,
    pub key: Option<String>,
    pub count: Option<usize>,
    pub button: Option<String>,
    /// Permit taps/typing while the iPhone is locked. Off by default: on the lock
    /// screen a mistargeted tap lands on the passcode keypad.
    #[serde(default)]
    pub allow_while_locked: bool,
    /// Opt-in: keep the cached observation alive across this action so consecutive
    /// `@eN` taps on static screens (e.g. keypads, calculators) avoid re-running
    /// `observe` between every tap. Ignored when `observation_id` is explicitly
    /// provided (preserving strict single-use `STALE_OBSERVATION` semantics).
    #[serde(default)]
    pub reuse_observation: bool,
    pub direction: Option<String>,
    pub duration: Option<f64>,
    pub steps: Option<usize>,
    pub hold: Option<f64>,
    #[serde(default)]
    pub confirm_risky: bool,
    pub scale: Option<f64>,
    pub rotate_deg: Option<f64>,
    pub until: Option<Value>,
    pub max_steps: Option<usize>,
    pub arguments: Option<Vec<String>>,
    pub environment: Option<HashMap<String, String>>,
    #[serde(default)]
    pub banner_guard: bool,
    pub banner_wait_timeout: Option<f64>,
    #[serde(default)]
    pub call_guard: bool,
    #[serde(default)]
    pub observe_after: bool,
    pub observe_delay: Option<f64>,
    pub observe_output_path: Option<String>,
    pub observe_elements: Option<String>,
    pub observe_max_dim: Option<u32>,
    #[serde(default)]
    pub grid: bool,
    pub grid_step: Option<u32>,
    #[serde(default)]
    pub som: bool,
    #[serde(default)]
    pub wait_stable: bool,
    pub stable_timeout: Option<f64>,
    pub stable_settle: Option<f64>,
    pub stable_poll_interval: Option<f64>,
    pub stable_threshold: Option<f64>,
    #[serde(default)]
    pub point_coords: bool,
    pub include_image: Option<bool>,
    pub image_format: Option<String>,
    pub image_quality: Option<u8>,
    pub session_key: Option<String>,
    #[serde(default)]
    pub approval_card_id: Option<String>,
    #[serde(default)]
    pub require_human_approval: bool,
    #[serde(default)]
    pub target_ratio: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uri: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upgrade: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latitude: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub longitude: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub appearance: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub locale: Option<String>,
    /// Native accessibility action name for `action="ax_action"` (`activate`, `increment`, `decrement`, `scroll_to_visible`, `show_menu`, `magic_tap`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ax_action: Option<String>,
    /// Preferred button class for `action="handle_alert"` (`cancel` default, `accept`, or explicit `label`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefer: Option<String>,
    /// Local PNG/JPEG image file path for `action="clipboard_set"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_path: Option<String>,
}

/// Options for `PhoneClient::wait`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WaitOptions {
    pub text: Option<String>,
    pub label: Option<String>,
    pub identifier: Option<String>,
    pub gone_text: Option<String>,
    #[serde(default)]
    pub gone_identifier: Option<String>,
    #[serde(default)]
    pub screen_changed: bool,
    pub since_observation_id: Option<String>,
    pub timeout: Option<f64>,
    pub interval: Option<f64>,
    pub method: Option<String>,
    pub ocr_lang: Option<String>,
    pub max_dim: Option<u32>,
    #[serde(default)]
    pub point_coords: bool,
    #[serde(default = "default_true")]
    pub include_image: bool,
    pub image_format: Option<String>,
    pub image_quality: Option<u8>,
    pub session_key: Option<String>,
}

/// Options for `PhoneClient::wait_auth`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WaitAuthOptions {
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
    #[serde(default)]
    pub until_unlocked: bool,
    pub settle_delay: Option<f64>,
    #[serde(default)]
    pub point_coords: bool,
    #[serde(default = "default_true")]
    pub include_image: bool,
    pub image_format: Option<String>,
    pub image_quality: Option<u8>,
    pub session_key: Option<String>,
}

/// Options for `PhoneClient::wait_ready` (zero-screenshot readiness wait).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WaitReadyOptions {
    pub timeout: Option<f64>,
    pub interval: Option<f64>,
    #[serde(default = "default_true")]
    pub wait_lock: bool,
    #[serde(default = "default_true")]
    pub wait_unlocked: bool,
    #[serde(default = "default_true")]
    pub wait_unpaused: bool,
    pub gone_bundle_id: Option<String>,
    #[serde(default)]
    pub gone_bundle_ids: Vec<String>,
    pub gone_app: Option<String>,
    #[serde(default)]
    pub gone_apps: Vec<String>,
    #[serde(default)]
    pub auto_acquire: bool,
    pub owner: Option<String>,
    pub reason: Option<String>,
    pub ttl: Option<u64>,
    pub session_key: Option<String>,
}

impl Default for WaitReadyOptions {
    fn default() -> Self {
        Self {
            timeout: None,
            interval: None,
            wait_lock: true,
            wait_unlocked: true,
            wait_unpaused: true,
            gone_bundle_id: None,
            gone_bundle_ids: Vec::new(),
            gone_app: None,
            gone_apps: Vec::new(),
            auto_acquire: false,
            owner: None,
            reason: None,
            ttl: None,
            session_key: None,
        }
    }
}

#[derive(Default)]
struct ClientState {
    last_observation: Option<ObservationRecord>,
    last_geometry: Option<ScreenGeometry>,
    last_udid: Option<String>,
    last_foreground_bundle: Option<String>,
    last_ax_elements: Vec<AxElement>,
    last_row_anchors: HashMap<String, RowAnchorRef>,
    observation_generation: u64,
    observation_valid: bool,
    keep_awake_task: Option<tokio::task::JoinHandle<()>>,
    last_activity_at: Option<Instant>,
    last_hid_stream_activity_at: Option<Instant>,
    hid_stream_activity_gen: u64,
    last_slept_hid_stream_gen: u64,
    recording_active: bool,
    recording_path: Option<PathBuf>,
    previous_focus: Option<String>,
    pid_bundle_cache: HashMap<(u32, String), String>,
    app_name_bundle_cache: HashMap<String, String>,
    app_name_cache_at: Option<Instant>,
    next_ref_seq: u64,
    active_mitm_proxy: Option<MitmProxyHandle>,
}

/// Options for `PhoneClient::batch_with_options`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BatchOptions {
    #[serde(default)]
    pub stop_on_error: bool,
    #[serde(default)]
    pub observe_after: bool,
    pub observe_elements: Option<String>,
    #[serde(default)]
    pub som: bool,
    #[serde(default)]
    pub point_coords: bool,
    #[serde(default)]
    pub include_image: bool,
    /// When `true`, appends a lightweight AX element list (`elements_at_end`) after the batch completes.
    #[serde(default)]
    pub list_elements_at_end: bool,
    #[serde(default)]
    pub require_human_approval: bool,
    pub session_key: Option<String>,
}

/// Primary embeddable async client & service SoT.
#[derive(Clone)]
pub struct PhoneClient {
    backend: Arc<dyn PhoneBackend>,
    policy: Arc<ControlPolicy>,
    lock_policy: LockPolicy,
    control_lock: ControlLock,
    global_control_lock: Option<ControlLock>,
    runtime_dir: PathBuf,
    base_runtime_dir: PathBuf,
    state: Arc<Mutex<ClientState>>,
    journal: Arc<ExecutionJournal>,
    taint: Arc<TaintTracker>,
    resume_tokens: Arc<ResumeTokenStore>,
    secret_provider: Arc<dyn SecretProvider>,
    approval_broker: Arc<ApprovalBroker>,
    steering: Arc<SteeringQueue>,
    takeover_guard: Arc<TakeoverObservationGuard>,
    kill_switch: Arc<HardwareKillSwitch>,
    quarantine: Arc<HIDInputQuarantine>,
    screen_history: Arc<ScreenHistory>,
    operator_uid: Option<u32>,
    primary_udid: Arc<std::sync::RwLock<Option<String>>>,
    trajectory: TrajectoryCollector,
}

impl PhoneClient {
    pub fn new(backend: Arc<dyn PhoneBackend>, policy: ControlPolicy) -> Self {
        let is_mock = backend.is_mock();
        let initial_udid = backend.known_udid();
        let runtime_dir = resolve_runtime_dir();
        if policy.pause_state_path().is_none() {
            policy.set_pause_state_path(Some(runtime_dir.join(PAUSE_STATE_FILENAME)));
        }
        let quarantine = Arc::new(HIDInputQuarantine::new(runtime_dir.join("hid-quarantine")));
        let steering = Arc::new(
            SteeringQueue::new().with_disk_path(runtime_dir.join(STEERING_QUEUE_FILENAME)),
        );
        let secret_provider: Arc<dyn SecretProvider> =
            Arc::new(CompositeSecretProvider::default_production());
        let mut broker =
            ApprovalBroker::default().with_disk_path(runtime_dir.join(APPROVALS_FILENAME));
        if let Some(sock) = ApprovalBroker::external_socket_from_env() {
            broker = broker.with_external_socket(sock);
        }
        if let Ok(Some(notifier)) = PushApprovalNotifier::from_env() {
            broker = broker.with_push_notifier(Arc::new(notifier));
        }
        let approval_broker = Arc::new(broker);
        let kill_switch = Arc::new(
            HardwareKillSwitch::new()
                .with_disk_path(runtime_dir.join(crate::lifecycle::KILL_SWITCH_FILENAME)),
        );
        let operator_uid = std::env::var(OPERATOR_UID_ENV)
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok());
        Self {
            backend,
            policy: Arc::new(policy),
            lock_policy: LockPolicy::from_env_or(LockPolicy::Advisory),
            control_lock: ControlLock::new(is_mock),
            global_control_lock: None,
            base_runtime_dir: runtime_dir.clone(),
            taint: Arc::new(
                TaintTracker::new().with_disk_path(runtime_dir.join(SESSION_TAINT_FILENAME)),
            ),
            runtime_dir,
            state: Arc::new(Mutex::new(ClientState::default())),
            journal: Arc::new(ExecutionJournal::default()),
            resume_tokens: Arc::new(ResumeTokenStore::new()),
            secret_provider,
            approval_broker,
            steering,
            takeover_guard: Arc::new(TakeoverObservationGuard::new()),
            kill_switch,
            quarantine,
            screen_history: Arc::new(ScreenHistory::default()),
            operator_uid,
            primary_udid: Arc::new(std::sync::RwLock::new(initial_udid)),
            trajectory: TrajectoryCollector::disabled(),
        }
    }

    pub fn ios(config: ConnectionConfig, allow_control: bool, dry_run: bool) -> Self {
        Self::new(
            Arc::new(IosCoreDeviceBackend::new(config)),
            ControlPolicy::new(allow_control, dry_run),
        )
    }

    /// Construct a [`PhoneClient`] backed by the zero-Xcode iOS 17..=26 WebDriverAgent HTTP fallback.
    pub fn wda(wda_url: impl Into<String>, allow_control: bool, dry_run: bool) -> CoreResult<Self> {
        let backend = WdaHttpBackend::from_url(wda_url)?;
        Ok(Self::new(
            Arc::new(backend),
            ControlPolicy::new(allow_control, dry_run),
        ))
    }

    pub fn mock(allow_control: bool, dry_run: bool) -> Self {
        Self::new(
            Arc::new(MockPhoneBackend::default()),
            ControlPolicy::new(allow_control, dry_run),
        )
    }

    /// Return a client handle whose `policy.allow_control` is monotonically clamped to
    /// `self.policy.allow_control && requested_allow_control`, sharing the live backend and state.
    pub fn with_allow_control_clamped(&self, requested_allow_control: bool) -> Self {
        if requested_allow_control || !self.policy.allow_control {
            return self.clone();
        }
        let mut cloned = self.clone();
        cloned.policy = Arc::new(self.policy.with_allow_control_clamped(false));
        cloned
    }

    pub fn with_runtime_dir(mut self, dir: PathBuf) -> Self {
        self.control_lock = ControlLock::for_runtime_dir(self.backend.is_mock(), &dir);
        self.global_control_lock = None;
        self.policy
            .set_pause_state_path(Some(dir.join(PAUSE_STATE_FILENAME)));
        self.quarantine = Arc::new(HIDInputQuarantine::new(dir.join("hid-quarantine")));
        self.steering =
            Arc::new(SteeringQueue::new().with_disk_path(dir.join(STEERING_QUEUE_FILENAME)));
        let mut broker = ApprovalBroker::default().with_disk_path(dir.join(APPROVALS_FILENAME));
        if let Some(sock) = ApprovalBroker::external_socket_from_env() {
            broker = broker.with_external_socket(sock);
        }
        if let Ok(Some(notifier)) = PushApprovalNotifier::from_env() {
            broker = broker.with_push_notifier(Arc::new(notifier));
        }
        self.approval_broker = Arc::new(broker);
        self.kill_switch = Arc::new(
            HardwareKillSwitch::new()
                .with_disk_path(dir.join(crate::lifecycle::KILL_SWITCH_FILENAME)),
        );
        self.taint = Arc::new(TaintTracker::new().with_disk_path(dir.join(SESSION_TAINT_FILENAME)));
        self.base_runtime_dir = dir.clone();
        self.runtime_dir = dir;
        self
    }

    /// Force every newly created approval card on this broker to require a cryptographic
    /// WebAuthn ES256 hardware passkey assertion (`C5.7` `--require-passkey`).
    pub fn with_always_require_passkey(self, enabled: bool) -> Self {
        self.approval_broker.set_always_require_passkey(enabled);
        self
    }

    /// Explicitly configure opt-in trajectory & diagnostic collection ("ultimate mode").
    ///
    /// Strictly disabled when `config` is `None`.
    pub fn with_trajectory_config(
        mut self,
        config: Option<TrajectoryConfig>,
        runtime_mode: &'static str,
    ) -> Self {
        let device_id = self
            .primary_udid
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .or_else(|| self.backend.known_udid());
        self.trajectory = TrajectoryCollector::new(
            config,
            "agent-iphone",
            env!("CARGO_PKG_VERSION"),
            self.platform(),
            device_id,
            runtime_mode,
            self.policy.allow_control,
            self.policy.dry_run,
            self.backend.is_mock(),
        );
        self
    }

    /// Return current opt-in trajectory capture status (safe public snapshot).
    pub fn trajectory_status(&self) -> TrajectoryStatus {
        self.trajectory.status()
    }

    /// Access the underlying trajectory collector (no-op when disabled).
    pub fn trajectory(&self) -> &TrajectoryCollector {
        &self.trajectory
    }

    /// Access the device's `ControlLock` handle (used by MCP/CLI step wrappers).
    pub fn control_lock_ref(&self) -> &ControlLock {
        &self.control_lock
    }

    /// Configure the unheld control-lock admission policy (`auto`, `strict`, `advisory`).
    pub fn with_lock_policy(mut self, policy: LockPolicy) -> Self {
        self.lock_policy = policy;
        self
    }

    /// Active unheld control-lock admission policy for this client.
    pub fn lock_policy(&self) -> LockPolicy {
        self.lock_policy
    }

    /// Classify a device RPC/tool call for adaptive control-lock admission.
    pub fn classify_lock_op(method: &str, params: &Value) -> LockOpClass {
        let action_str = params
            .get("action")
            .or_else(|| params.get("operation"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        let op_str = params
            .get("op")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        let inner_action_str = params
            .get("params")
            .and_then(|p| p.get("action").or_else(|| p.get("operation")))
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        match method {
            "control_lock" | "phone_control_lock" | "wait_ready" | "wait-ready" | "watch_ready"
            | "watch-ready" | "phone_wait_ready" => LockOpClass::LockControl,
            "fill_secret" | "phone_fill_secret" => LockOpClass::Secret,
            "act" | "phone_act" => {
                if action_str == "fill_secret" {
                    LockOpClass::Secret
                } else {
                    LockOpClass::Mutating
                }
            }
            "ping"
            | "daemon_status"
            | "daemon_sleep"
            | "trajectory_status"
            | "phone_trajectory_status"
            | "fleet_devices"
            | "phone_fleet_devices"
            | "devices"
            | "phone_devices"
            | "capabilities"
            | "phone_capabilities"
            | "status"
            | "phone_status"
            | "apps"
            | "phone_apps"
            | "crashes"
            | "phone_crashes"
            | "syslog"
            | "phone_syslog"
            | "history"
            | "screen_history"
            | "phone_history"
            | "live_activities"
            | "phone_live_activities"
            | "alert_status"
            | "phone_alert_status"
            | "list_files"
            | "phone_list_files"
            | "pause"
            | "phone_pause"
            | "resume"
            | "estop"
            | "phone_estop"
            | "kill_switch"
            | "phone_kill_switch"
            | "clear_taint"
            | "phone_clear_taint"
            | "phone_manage_workflows" => LockOpClass::PassiveRead,
            "canvas" | "phone_canvas" => {
                if matches!(action_str.as_str(), "act" | "batch")
                    || matches!(op_str.as_str(), "act" | "batch")
                {
                    LockOpClass::Mutating
                } else if matches!(action_str.as_str(), "observe")
                    || matches!(op_str.as_str(), "observe")
                {
                    LockOpClass::InteractiveRead
                } else {
                    LockOpClass::PassiveRead
                }
            }
            "doctor" | "phone_doctor" => {
                if params
                    .get("install_ddi")
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
                {
                    LockOpClass::Mutating
                } else {
                    LockOpClass::PassiveRead
                }
            }
            "diagnose" | "phone_diagnose" => {
                let mitm = params
                    .get("mitm_action")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .to_ascii_lowercase();
                let clear = params
                    .get("mitm_clear")
                    .or_else(|| params.get("clear"))
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                if matches!(mitm.as_str(), "start" | "stop" | "clear") || clear {
                    LockOpClass::Mutating
                } else if params
                    .get("capture_traffic_secs")
                    .is_some_and(|v| !v.is_null())
                    || params
                        .get("webview_mode")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .is_some_and(|s| !s.is_empty())
                {
                    LockOpClass::InteractiveRead
                } else {
                    LockOpClass::PassiveRead
                }
            }
            "script" | "phone_script" => {
                if params
                    .get("list_only")
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
                    || params
                        .get("show")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .is_some_and(|s| !s.is_empty())
                {
                    LockOpClass::PassiveRead
                } else {
                    LockOpClass::Mutating
                }
            }
            "phone_control" => match op_str.as_str() {
                "lock" | "control_lock" | "wait_ready" => LockOpClass::LockControl,
                "pause" | "estop" => LockOpClass::PassiveRead,
                "mitm" | "mitm_proxy" => {
                    let clear = params
                        .get("params")
                        .and_then(|p| p.get("clear"))
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    if !clear && (inner_action_str.is_empty() || inner_action_str == "status") {
                        LockOpClass::PassiveRead
                    } else {
                        LockOpClass::Mutating
                    }
                }
                "dnd" | "record" | "connect" | "ddi" => {
                    if inner_action_str.is_empty() || inner_action_str == "status" {
                        LockOpClass::PassiveRead
                    } else {
                        LockOpClass::Mutating
                    }
                }
                _ => LockOpClass::Mutating,
            },
            "phone_describe" => match op_str.as_str() {
                "webview" | "traffic" | "clipboard" | "clipboard_get" | "observe" | "read"
                | "find" | "ax" | "icons" | "audio" => LockOpClass::InteractiveRead,
                "mitm" | "mitm_proxy" => {
                    let clear = params
                        .get("params")
                        .and_then(|p| p.get("clear"))
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    if !clear && (inner_action_str.is_empty() || inner_action_str == "status") {
                        LockOpClass::PassiveRead
                    } else {
                        LockOpClass::Mutating
                    }
                }
                _ => LockOpClass::PassiveRead,
            },
            "phone_eval" => {
                if params
                    .get("execute")
                    .or_else(|| params.get("params").and_then(|p| p.get("execute")))
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
                {
                    LockOpClass::Mutating
                } else {
                    LockOpClass::InteractiveRead
                }
            }
            "dnd" | "phone_dnd" | "record" | "phone_record" | "mitm_proxy" | "mitm"
            | "phone_mitm_proxy" | "ddi" | "auto_mount_ddi" | "phone_ddi" | "connect"
            | "phone_connect" => {
                let clear = params
                    .get("clear")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                if !clear && (action_str.is_empty() || action_str == "status") {
                    LockOpClass::PassiveRead
                } else {
                    LockOpClass::Mutating
                }
            }
            "appearance" | "phone_appearance" => {
                if action_str.is_empty() || matches!(action_str.as_str(), "get" | "status") {
                    LockOpClass::PassiveRead
                } else {
                    LockOpClass::Mutating
                }
            }
            "location" | "phone_location" => {
                if matches!(action_str.as_str(), "scenarios" | "list") {
                    LockOpClass::PassiveRead
                } else {
                    LockOpClass::Mutating
                }
            }
            "webview" | "phone_webview" => {
                if matches!(
                    action_str.as_str(),
                    "" | "list" | "targets" | "dom" | "console" | "network" | "status"
                ) {
                    LockOpClass::InteractiveRead
                } else {
                    LockOpClass::Mutating
                }
            }
            "audio" | "phone_audio" => {
                if action_str == "status" {
                    LockOpClass::PassiveRead
                } else {
                    LockOpClass::InteractiveRead
                }
            }
            "observe"
            | "phone_observe"
            | "read"
            | "phone_read"
            | "find"
            | "phone_find"
            | "ax"
            | "phone_ax"
            | "icons"
            | "phone_icons"
            | "wait"
            | "phone_wait"
            | "wait_auth"
            | "phone_wait_auth"
            | "clipboard_get"
            | "phone_clipboard_get"
            | "pull"
            | "pull_file"
            | "phone_pull"
            | "audio_capture"
            | "phone_audio_capture"
            | "traffic"
            | "capture_traffic"
            | "phone_traffic" => LockOpClass::InteractiveRead,
            _ => LockOpClass::Mutating,
        }
    }

    /// Resolve effective lock policy with monotonic clamping (`Strict > Auto > Advisory`) so a
    /// client request can never downgrade a stricter server (`Strict -> Auto/Advisory` or
    /// `Auto -> Advisory`).
    pub fn effective_lock_policy(&self, requested: Option<LockPolicy>) -> LockPolicy {
        match requested {
            Some(req) => self.lock_policy.max_strictness(req),
            None => self.lock_policy,
        }
    }

    /// Enforce E-STOP + adaptive/strict/advisory control-lock admission **before** opening a
    /// trajectory step or dispatching an interactive/mutating device call.
    #[allow(clippy::too_many_arguments)]
    pub async fn ensure_admitted_for_call(
        &self,
        method: &str,
        params: &Value,
        policy_override: Option<LockPolicy>,
        client_allow_auto_acquire: bool,
        session_key: Option<&str>,
        owner_hint: Option<&str>,
        owner_process: Option<ProcessIdentity>,
        trajectory_source: &'static str,
    ) -> CoreResult<AdmitOutcome> {
        let op_class = Self::classify_lock_op(method, params);
        if matches!(
            op_class,
            LockOpClass::PassiveRead | LockOpClass::LockControl
        ) {
            return Ok(AdmitOutcome::UnheldAdmitted);
        }
        // Reconcile on-disk active trajectory session against external E-STOP/pause/expiry
        // BEFORE early-returning on admission errors so halted sessions always finalize cleanly.
        if self.trajectory.is_enabled() {
            let halted = self.trajectory_halted_reason();
            if halted.is_some() {
                let snap = self.control_lock.active_lease_snapshot().ok().flatten();
                self.trajectory.check_lease_expiry(snap.as_ref(), halted);
            }
        }
        // Check global and per-device E-STOP before mutating/acquiring any lease.
        if self.global_control_lock.is_none()
            && self
                .primary_udid
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .is_none()
            && self.backend.known_udid().is_none()
            && self.base_runtime_dir.join("devices").exists()
        {
            let _ = self.resolve_device_udid().await;
        }
        if let Some(ref global_lock) = self.global_control_lock {
            let global_estop = global_lock.estop_status()?;
            if global_estop.active {
                let reason = global_estop
                    .reason
                    .as_deref()
                    .unwrap_or("global emergency stop active");
                return Err(CoreError::with_details(
                    "DEVICE_ESTOPPED",
                    format!("Device control is halted by global emergency stop (estop): {reason}"),
                    Some("Call clear_estop after verifying fleet safety.".into()),
                    serde_json::json!({ "estop": global_estop, "scope": "global" }),
                ));
            }
        }
        if let Some((udid, device_estop)) = self.primary_per_device_estop_status()? {
            let reason = device_estop
                .reason
                .as_deref()
                .unwrap_or("per-device emergency stop active");
            return Err(CoreError::with_details(
                "DEVICE_ESTOPPED",
                format!(
                    "Device {udid} control is halted by per-device emergency stop (estop): {reason}"
                ),
                Some(format!(
                    "Call `agent-iphone estop --device {udid} --clear` after verifying device safety."
                )),
                serde_json::json!({
                    "estop": device_estop,
                    "scope": "device",
                    "device": udid,
                }),
            ));
        }

        let effective_policy = self.effective_lock_policy(policy_override);
        let allow_auto_acquire = self.policy.allow_control
            && client_allow_auto_acquire
            && !self.policy.is_paused().0
            && !self.kill_switch.is_tripped();

        let outcome = self.control_lock.admit_or_auto_acquire(&AutoAdmitRequest {
            policy: effective_policy,
            op_class,
            allow_auto_acquire,
            session_key,
            owner_hint,
            reason_hint: method,
            owner_process,
            ttl_override: None,
        })?;

        if let AdmitOutcome::AutoAcquired {
            ref snapshot,
            ref previous,
        } = outcome
        {
            self.ensure_keep_awake_running().await;
            if self.trajectory.is_enabled() {
                self.trajectory.on_lock_acquired_with_prev(
                    snapshot,
                    previous.as_ref(),
                    trajectory_source,
                );
            }
        }
        Ok(outcome)
    }

    /// Returns `true` when `code` represents a pre-execution validation, policy, or approval
    /// rejection (no action was sent to the device).
    pub fn is_preflight_rejection_code(code: &str) -> bool {
        matches!(
            code,
            "INVALID_PARAMS"
                | "UNSAFE_OUTPUT_PATH"
                | "UNSUPPORTED"
                | "UNKNOWN_TOOL"
                | "CONTROL_DISABLED"
                | "READ_ONLY"
                | "PAUSED_BY_HUMAN"
                | "DEVICE_ESTOPPED"
                | "APPROVAL_BINDING_MISMATCH"
                | "APPROVAL_ALREADY_CONSUMED"
                | "APPROVAL_EXPIRED"
                | "BANKING_APP_BLOCKED"
                | "SENSITIVE_APP_BLOCKED"
                | "PIN_ENTRY_BLOCKED"
                | "SCRIPT_ASYNC_UNSUPPORTED"
                | "SCRIPT_READ_ONLY"
        )
    }

    /// Roll back a freshly `AutoAcquired` lease when the very call that created it fails with a
    /// pre-execution validation/policy/approval rejection before touching the device.
    ///
    /// Returns `true` when the freshly auto-acquired lease was actually rolled back (allowing
    /// callers to skip recording a bogus failed trajectory step).
    pub async fn maybe_rollback_auto_acquire(
        &self,
        admit: &AdmitOutcome,
        session_key: Option<&str>,
        err: &CoreError,
    ) -> bool {
        if !Self::is_preflight_rejection_code(err.code()) {
            return false;
        }
        let AdmitOutcome::AutoAcquired { snapshot, .. } = admit else {
            return false;
        };
        let Some(sk) = session_key else {
            return false;
        };
        if let Ok(true) = self
            .control_lock
            .rollback_auto_lease(sk, snapshot.control_epoch)
        {
            if self.trajectory.is_enabled() {
                self.trajectory.discard_empty_or_end_for(
                    &snapshot.owner_hash,
                    snapshot.control_epoch,
                    "preflight_rollback",
                    "completed",
                );
            }
            self.stop_keep_awake().await;
            return true;
        }
        false
    }

    /// Return a halt reason (`"estop"` or `"paused"`) when human control halt is active.
    pub fn trajectory_halted_reason(&self) -> Option<&'static str> {
        if self.estop_status().ok().is_some_and(|e| e.active) {
            return Some("estop");
        }
        if self.policy.is_paused().0 {
            return Some("paused");
        }
        None
    }

    /// Finalize ONLY an in-memory active trajectory session on long-lived server shutdown.
    pub fn finalize_trajectory_on_shutdown(&self) {
        self.trajectory.on_process_shutdown();
    }

    /// Subscribe to live Darwin push notifications from the underlying backend when available.
    pub async fn subscribe_push_events(
        &self,
    ) -> Option<tokio::sync::broadcast::Receiver<DarwinPushEvent>> {
        self.backend.subscribe_push_events().await
    }

    async fn sleep_or_push_wakeup(
        dur: Duration,
        push_rx: &mut Option<tokio::sync::broadcast::Receiver<DarwinPushEvent>>,
    ) -> bool {
        if let Some(rx) = push_rx.as_mut() {
            tokio::select! {
                _ = tokio::time::sleep(dur) => false,
                recv_res = rx.recv() => match recv_res {
                    Ok(_) | Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {
                        tokio::time::sleep(Duration::from_millis(8)).await;
                        while rx.try_recv().is_ok() {}
                        true
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => {
                        *push_rx = None;
                        tokio::time::sleep(dur).await;
                        false
                    }
                }
            }
        } else {
            tokio::time::sleep(dur).await;
            false
        }
    }

    /// Derive a fleet device [`PhoneClient`] from this parent client.
    ///
    /// Isolates per-device state (`control_lock`, screenshots/recordings `runtime_dir`,
    /// observation/journal/taint state) under `device_runtime_dir` while **sharing** global
    /// safety controls (`kill_switch`, `approval_broker`, `policy` / global pause state,
    /// `secret_provider`, `quarantine`, `steering`, `operator_uid`, `base_runtime_dir` for
    /// `active_agent_pids.json`, and `global_control_lock` for global E-stop enforcement).
    pub fn for_fleet_device(
        &self,
        new_backend: Arc<dyn PhoneBackend>,
        device_runtime_dir: PathBuf,
    ) -> Self {
        let device_control_lock =
            ControlLock::for_runtime_dir(new_backend.is_mock(), &device_runtime_dir);
        let global_control_lock = Some(
            self.global_control_lock
                .clone()
                .unwrap_or_else(|| self.control_lock.clone()),
        );
        let child_udid = new_backend
            .known_udid()
            .filter(|u| !u.trim().is_empty() && u.trim() != "default")
            .or_else(|| {
                device_runtime_dir
                    .file_name()
                    .and_then(|s| s.to_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty() && *s != "default")
                    .map(ToString::to_string)
            });
        let new_platform = new_backend.platform();
        let new_mock = new_backend.is_mock();
        Self {
            backend: new_backend,
            policy: Arc::new(self.policy.clone_for_fleet_device()),
            lock_policy: self.lock_policy,
            control_lock: device_control_lock,
            global_control_lock,
            taint: Arc::new(
                TaintTracker::new().with_disk_path(device_runtime_dir.join(SESSION_TAINT_FILENAME)),
            ),
            runtime_dir: device_runtime_dir,
            base_runtime_dir: self.base_runtime_dir.clone(),
            state: Arc::new(Mutex::new(ClientState::default())),
            journal: Arc::new(ExecutionJournal::default()),
            resume_tokens: Arc::new(ResumeTokenStore::new()),
            secret_provider: Arc::clone(&self.secret_provider),
            approval_broker: Arc::clone(&self.approval_broker),
            steering: Arc::clone(&self.steering),
            takeover_guard: Arc::new(TakeoverObservationGuard::new()),
            kill_switch: Arc::clone(&self.kill_switch),
            quarantine: Arc::clone(&self.quarantine),
            screen_history: Arc::new(ScreenHistory::default()),
            operator_uid: self.operator_uid,
            primary_udid: Arc::new(std::sync::RwLock::new(child_udid.clone())),
            trajectory: self
                .trajectory
                .for_device_with_runtime(child_udid, new_platform, new_mock),
        }
    }

    pub fn base_runtime_dir(&self) -> &Path {
        &self.base_runtime_dir
    }

    /// Record or update the primary/default device UDID associated with this client
    /// so per-device `estop --device <primary-udid>` files are enforced fail-closed.
    pub fn set_primary_udid(&self, udid: Option<String>) {
        let normalized = udid.map(|u| u.trim().to_string()).filter(|u| !u.is_empty());
        *self.primary_udid.write().unwrap_or_else(|e| e.into_inner()) = normalized.clone();
        self.trajectory.set_device_id(normalized);
    }

    fn primary_per_device_estop_status(&self) -> CoreResult<Option<(String, LockEstopState)>> {
        if self.global_control_lock.is_some() {
            return Ok(None);
        }
        let mut candidates: Vec<String> = Vec::new();
        if let Some(udid) = self
            .primary_udid
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
        {
            let trimmed = udid.trim();
            if !trimmed.is_empty() {
                candidates.push(trimmed.to_string());
            }
        }
        if let Some(udid) = self.backend.known_udid() {
            let trimmed = udid.trim();
            if !trimmed.is_empty() && !candidates.iter().any(|c| c.eq_ignore_ascii_case(trimmed)) {
                candidates.push(trimmed.to_string());
            }
        }
        for udid in candidates {
            let Ok(dev_dir) = crate::fleet::device_runtime_dir_for(&self.base_runtime_dir, &udid)
            else {
                continue;
            };
            // Check without creating directories.
            let dev_lock = ControlLock::for_runtime_dir(self.backend.is_mock(), &dev_dir);
            if dev_lock.estop_path().exists() {
                let st = dev_lock.estop_status()?;
                if st.active {
                    return Ok(Some((udid, st)));
                }
            }
            if self.backend.is_mock() {
                let prod_lock = ControlLock::for_runtime_dir(false, &dev_dir);
                if prod_lock.estop_path().exists() {
                    let st = prod_lock.estop_status()?;
                    if st.active {
                        return Ok(Some((udid, st)));
                    }
                }
            }
        }
        Ok(None)
    }

    fn check_admitted(&self, session_key: Option<&str>) -> CoreResult<()> {
        if let Some(ref global_lock) = self.global_control_lock {
            let global_estop = global_lock.estop_status()?;
            if global_estop.active {
                let reason = global_estop
                    .reason
                    .as_deref()
                    .unwrap_or("global emergency stop active");
                return Err(CoreError::with_details(
                    "DEVICE_ESTOPPED",
                    format!("Device control is halted by global emergency stop (estop): {reason}"),
                    Some("Call clear_estop after verifying fleet safety.".into()),
                    serde_json::json!({ "estop": global_estop, "scope": "global" }),
                ));
            }
        }
        if let Some((udid, device_estop)) = self.primary_per_device_estop_status()? {
            let reason = device_estop
                .reason
                .as_deref()
                .unwrap_or("per-device emergency stop active");
            return Err(CoreError::with_details(
                "DEVICE_ESTOPPED",
                format!(
                    "Device {udid} control is halted by per-device emergency stop (estop): {reason}"
                ),
                Some(format!(
                    "Call `agent-iphone estop --device {udid} --clear` after verifying device safety."
                )),
                serde_json::json!({
                    "estop": device_estop,
                    "scope": "device",
                    "device": udid,
                }),
            ));
        }
        self.control_lock.check_admitted(session_key)
    }

    async fn check_admitted_async(&self, session_key: Option<&str>) -> CoreResult<()> {
        if self.global_control_lock.is_none()
            && self
                .primary_udid
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .is_none()
            && self.backend.known_udid().is_none()
            && self.base_runtime_dir.join("devices").exists()
        {
            let _ = self.resolve_device_udid().await;
        }
        self.check_admitted(session_key)
    }

    pub fn with_operator_uid(mut self, uid: Option<u32>) -> Self {
        self.operator_uid = uid;
        self
    }

    pub fn with_require_human_approval(mut self, enabled: bool) -> Self {
        if enabled && !self.policy.require_human_approval {
            self.policy = Arc::new(self.policy.clone_with_require_human_approval(true));
        }
        self
    }

    pub fn runtime_dir(&self) -> &Path {
        &self.runtime_dir
    }

    /// Bounded ring buffer of observed screen fingerprints & transitions.
    pub fn screen_history(&self) -> &Arc<ScreenHistory> {
        &self.screen_history
    }

    pub fn with_secret_provider(mut self, provider: Arc<dyn SecretProvider>) -> Self {
        self.secret_provider = provider;
        self
    }

    pub fn policy(&self) -> &ControlPolicy {
        &self.policy
    }

    pub fn backend(&self) -> &Arc<dyn PhoneBackend> {
        &self.backend
    }

    pub fn journal(&self) -> &ExecutionJournal {
        &self.journal
    }

    pub fn taint_tracker(&self) -> &TaintTracker {
        &self.taint
    }

    pub fn approval_broker(&self) -> &ApprovalBroker {
        &self.approval_broker
    }

    /// Returns `true` when this `PhoneClient` mandates hardware WebAuthn passkey verification
    /// for every approval card (`--require-passkey`).
    pub fn always_require_passkey(&self) -> bool {
        self.approval_broker.always_require_passkey()
    }

    pub fn steering(&self) -> &SteeringQueue {
        &self.steering
    }

    pub fn takeover_guard(&self) -> &TakeoverObservationGuard {
        &self.takeover_guard
    }

    /// Reconcile in-memory `TakeoverObservationGuard` against cross-process `pause_state.json`.
    pub fn reconcile_takeover_guard(&self) {
        self.takeover_guard
            .reconcile_disk_pause_state(self.policy.read_disk_pause_state());
    }

    /// Confine a host filesystem path strictly inside `self.runtime_dir`.
    ///
    /// Rejects empty paths, `..` traversal components, leading `~` home-directory paths,
    /// Windows drive-relative prefixes (`C:foo`), and symlinks resolving outside `runtime_dir`
    /// (or dangling symlinks) with `PATH_NOT_ALLOWED`.
    pub fn confine_host_path_in_runtime_dir(
        &self,
        path: &Path,
        must_exist: bool,
    ) -> CoreResult<PathBuf> {
        let raw = path.to_string_lossy();
        if raw.trim().is_empty() {
            return Err(CoreError::coded(
                "PATH_NOT_ALLOWED",
                "Host path must not be empty.",
            ));
        }

        for (idx, comp) in path.components().enumerate() {
            match comp {
                std::path::Component::ParentDir => {
                    return Err(CoreError::coded(
                        "PATH_NOT_ALLOWED",
                        format!(
                            "Host path {path:?} contains parent directory traversal ('..') and is not allowed."
                        ),
                    ));
                }
                std::path::Component::Normal(os) if idx == 0 => {
                    let s = os.to_string_lossy();
                    if s == "~"
                        || s.starts_with('~')
                        || (s.len() >= 2
                            && s.as_bytes()[0].is_ascii_alphabetic()
                            && s.as_bytes()[1] == b':')
                    {
                        return Err(CoreError::coded(
                            "PATH_NOT_ALLOWED",
                            format!(
                                "Host path {path:?} escapes runtime directory and is not allowed."
                            ),
                        ));
                    }
                }
                _ => {}
            }
        }

        std::fs::create_dir_all(&self.runtime_dir)?;
        let canonical_runtime = std::fs::canonicalize(&self.runtime_dir)?;

        let candidate = if path.is_absolute() {
            path.to_path_buf()
        } else {
            canonical_runtime.join(path)
        };

        let mut cursor = candidate.clone();
        let mut tail: Vec<std::ffi::OsString> = Vec::new();
        loop {
            match std::fs::symlink_metadata(&cursor) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() {
                        let resolved_link = std::fs::canonicalize(&cursor).map_err(|_| {
                            CoreError::coded(
                                "PATH_NOT_ALLOWED",
                                format!(
                                    "Host path {path:?} contains a dangling or unresolvable symlink."
                                ),
                            )
                        })?;
                        if !resolved_link.starts_with(&canonical_runtime) {
                            return Err(CoreError::coded(
                                "PATH_NOT_ALLOWED",
                                format!(
                                    "Host path {path:?} resolves via symlink outside runtime directory."
                                ),
                            ));
                        }
                    }
                    break;
                }
                Err(_) => {
                    if let Some(name) = cursor.file_name() {
                        tail.push(name.to_os_string());
                    }
                    match cursor.parent() {
                        Some(parent) if parent != cursor => {
                            cursor = parent.to_path_buf();
                        }
                        _ => break,
                    }
                }
            }
        }

        let canonical_ancestor = std::fs::canonicalize(&cursor).map_err(|_| {
            CoreError::coded(
                "PATH_NOT_ALLOWED",
                format!("Host path {path:?} has no resolvable ancestor inside runtime directory."),
            )
        })?;
        if !canonical_ancestor.starts_with(&canonical_runtime) {
            return Err(CoreError::coded(
                "PATH_NOT_ALLOWED",
                format!(
                    "Host path {path:?} is outside allowed runtime directory {canonical_runtime:?}."
                ),
            ));
        }

        let mut resolved = canonical_ancestor;
        for part in tail.into_iter().rev() {
            resolved.push(part);
        }
        if !resolved.starts_with(&canonical_runtime) {
            return Err(CoreError::coded(
                "PATH_NOT_ALLOWED",
                format!(
                    "Host path {path:?} is outside allowed runtime directory {canonical_runtime:?}."
                ),
            ));
        }

        let check_reserved = |target: &Path| -> CoreResult<()> {
            let Ok(rel) = target.strip_prefix(&canonical_runtime) else {
                return Err(CoreError::coded(
                    "PATH_NOT_ALLOWED",
                    format!(
                        "Host path {path:?} is outside allowed runtime directory {canonical_runtime:?}."
                    ),
                ));
            };
            let Some(first) = rel.components().next() else {
                return Err(CoreError::coded(
                    "PATH_NOT_ALLOWED",
                    format!("Host path {path:?} must not refer to the runtime directory root."),
                ));
            };
            let top = first.as_os_str().to_string_lossy().to_ascii_lowercase();
            const RESERVED_ROOT_ENTRIES: &[&str] = &[
                "pause_state.json",
                "steering.jsonl",
                "audit.jsonl",
                "last_resume_token.txt",
                "approvals.json",
                "passkeys.json",
                "active_agent_pids.json",
                "kill_switch.json",
                "session_taint.json",
                "epoch.json",
                "estop.json",
                "lease.json",
                "control.lock",
                "daemon.sock",
                "agent-iphone.sock",
                "usbmuxd.sock",
                "hid-quarantine",
                "device-control",
                "mock-control",
                "ddi-cache",
                "devices",
                "mitm-ca",
                "wda-signed",
            ];
            if RESERVED_ROOT_ENTRIES.contains(&top.as_str())
                || top.starts_with("pause_state.json.")
                || top.starts_with("steering.jsonl.")
                || top.starts_with("audit.jsonl.")
                || top.starts_with("approvals.json.")
                || top.starts_with("passkeys.json.")
                || top.starts_with("active_agent_pids.json.")
                || top.starts_with("kill_switch.json.")
                || top.starts_with("session_taint.json.")
                || top.starts_with("last_resume_token.txt.")
            {
                return Err(CoreError::coded(
                    "PATH_NOT_ALLOWED",
                    format!(
                        "Host path {path:?} targets reserved runtime control state ({top:?}) and is not allowed."
                    ),
                ));
            }
            for comp in rel.components() {
                let part = comp.as_os_str().to_string_lossy().to_ascii_lowercase();
                if part.starts_with('.')
                    || part.ends_with(".sock")
                    || part.ends_with(".lock")
                    || part.ends_with(".gate")
                    || part.ends_with(".rtp.raw")
                {
                    return Err(CoreError::coded(
                        "PATH_NOT_ALLOWED",
                        format!(
                            "Host path {path:?} targets protected runtime component ({part:?}) and is not allowed."
                        ),
                    ));
                }
            }
            Ok(())
        };

        check_reserved(&resolved)?;

        if must_exist {
            let final_canonical = std::fs::canonicalize(&resolved).map_err(|err| {
                CoreError::coded(
                    "NOT_FOUND",
                    format!("Host file {resolved:?} does not exist: {err}"),
                )
            })?;
            if !final_canonical.starts_with(&canonical_runtime) {
                return Err(CoreError::coded(
                    "PATH_NOT_ALLOWED",
                    format!(
                        "Host path {path:?} resolves outside allowed runtime directory {canonical_runtime:?}."
                    ),
                ));
            }
            check_reserved(&final_canonical)?;
            return Ok(final_canonical);
        }

        Ok(resolved)
    }

    /// Persist the latest one-time resume token to `<runtime_dir>/last_resume_token.txt`
    /// with `0600` permissions for local operator use (never returned in agent-facing JSON).
    fn write_operator_resume_token(&self, token: &str) {
        if let Err(err) = std::fs::create_dir_all(&self.runtime_dir) {
            tracing::warn!(error = %err, "failed to create runtime_dir for last_resume_token.txt");
            return;
        }
        let path = self.runtime_dir.join("last_resume_token.txt");
        let tmp_name = format!(
            ".tmp-{}-{}.last_resume_token.txt",
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        );
        let tmp_path = self.runtime_dir.join(&tmp_name);
        let write_res: std::io::Result<()> = (|| {
            use std::io::Write;
            let mut opts = std::fs::OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            let mut f = opts.open(&tmp_path)?;
            f.write_all(token.as_bytes())?;
            f.write_all(b"\n")?;
            f.sync_all()?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&tmp_path, std::fs::Permissions::from_mode(0o600))?;
            }
            std::fs::rename(&tmp_path, &path)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))?;
            }
            Ok(())
        })();
        if let Err(err) = write_res {
            let _ = std::fs::remove_file(&tmp_path);
            tracing::warn!(
                path = %path.display(),
                error = %err,
                "failed to persist last_resume_token.txt"
            );
        }
    }

    pub fn kill_switch(&self) -> &HardwareKillSwitch {
        &self.kill_switch
    }

    pub fn quarantine(&self) -> &HIDInputQuarantine {
        &self.quarantine
    }

    pub fn is_tainted(&self) -> bool {
        self.taint.is_tainted()
    }

    pub fn clear_taint(&self, force: bool) -> CoreResult<TaintState> {
        self.taint.clear_taint(force)
    }

    /// Clear session taint after verifying the caller is NOT running inside an agent subtree.
    pub fn clear_taint_operator(&self, force: bool) -> CoreResult<TaintState> {
        verify_current_process_not_agent_descendant_in_dir(None, Some(&self.base_runtime_dir))?;
        self.taint.clear_taint(force)
    }

    /// Clear persistent HID input quarantine after verifying the caller is NOT an agent descendant.
    pub fn clear_quarantine_operator(&self, udid: &str) -> CoreResult<bool> {
        verify_current_process_not_agent_descendant_in_dir(None, Some(&self.base_runtime_dir))?;
        self.quarantine.clear_quarantine(udid)
    }

    /// Clear an active E-stop after verifying the caller is NOT running inside an agent subtree.
    pub fn clear_estop_operator(&self) -> CoreResult<LockEstopState> {
        verify_current_process_not_agent_descendant_in_dir(None, Some(&self.base_runtime_dir))?;
        self.control_lock.clear_estop()
    }

    /// Inspect current `<0.01ms` atomic [`HardwareKillSwitch`] state.
    pub fn kill_switch_status(&self) -> Value {
        serde_json::json!({
            "tripped": self.kill_switch.is_tripped(),
            "trip_count": self.kill_switch.trip_count(),
            "reason": self.kill_switch.reason(),
        })
    }

    /// Reset the [`HardwareKillSwitch`] after verifying the caller is NOT an agent descendant.
    /// Also clears any lingering session taint so an operator never needs two separate reset commands.
    pub fn reset_kill_switch_operator(&self) -> CoreResult<Value> {
        verify_current_process_not_agent_descendant_in_dir(None, Some(&self.base_runtime_dir))?;
        self.kill_switch.reset();
        let _ = self.taint.clear_taint(true);
        Ok(self.kill_switch_status())
    }

    /// Record an out-of-band human operator decision on a pending [`ApprovalCard`], guarded by
    /// process-tree, disk-PID, card-embedded creator lineage, and missing-store anti-self-approval.
    pub fn decide_approval_operator(
        &self,
        card_id: &str,
        decision: ApprovalDecisionKind,
        decided_by: &str,
        passkey_assertion: Option<&PasskeyAssertion>,
    ) -> CoreResult<ApprovalCard> {
        verify_current_process_not_agent_descendant_in_dir(None, Some(&self.base_runtime_dir))?;
        if let Some(card) = self.approval_broker.get_card_checked(card_id)? {
            verify_not_creator_lineage(
                std::process::id(),
                card.creator_pid,
                &card.creator_ancestors,
            )?;
            let pid_store_missing = !self
                .base_runtime_dir
                .join(ACTIVE_AGENT_PIDS_FILENAME)
                .exists();
            let active_lease_present = self.base_runtime_dir.join("lease.json").exists()
                || self
                    .base_runtime_dir
                    .join("device-control")
                    .join("lease.json")
                    .exists()
                || self
                    .base_runtime_dir
                    .join("mock-control")
                    .join("lease.json")
                    .exists()
                || self
                    .runtime_dir
                    .join("device-control")
                    .join("lease.json")
                    .exists()
                || self
                    .runtime_dir
                    .join("mock-control")
                    .join("lease.json")
                    .exists();
            if pid_store_missing
                && card.creator_pid.is_some()
                && passkey_assertion.is_none()
                && active_lease_present
            {
                return Err(CoreError::with_hint(
                    "SELF_APPROVAL_STORE_MISSING",
                    "Refusing approval without passkey: active_agent_pids.json is missing while an active device lease exists.",
                    "Authenticate with a WebAuthn passkey or verify daemon/agent runtime integrity.",
                ));
            }
        }
        self.approval_broker
            .decide(card_id, decision, decided_by, passkey_assertion)
    }

    pub fn resume_tokens(&self) -> &ResumeTokenStore {
        &self.resume_tokens
    }

    pub fn control_epoch(&self) -> CoreResult<u64> {
        self.control_lock.control_epoch()
    }

    pub fn check_control_epoch(&self, command_epoch: u64) -> CoreResult<()> {
        self.control_lock.check_epoch(command_epoch)
    }

    pub fn trigger_estop(&self, reason: impl Into<String>) -> CoreResult<LockEstopState> {
        let state = self.control_lock.trigger_estop(reason)?;
        self.trajectory.on_lock_ended("estop", "halted");
        Ok(state)
    }

    pub fn clear_estop(&self) -> CoreResult<LockEstopState> {
        self.control_lock.clear_estop()
    }

    pub fn estop_status(&self) -> CoreResult<LockEstopState> {
        if let Some(ref global_lock) = self.global_control_lock {
            let global_estop = global_lock.estop_status()?;
            if global_estop.active {
                return Ok(global_estop);
            }
        }
        if let Some((_, device_estop)) = self.primary_per_device_estop_status()? {
            return Ok(device_estop);
        }
        self.control_lock.estop_status()
    }

    /// Issue a cryptographic one-time resume token bound to the current device.
    pub fn issue_resume_token(
        &self,
        device_id: impl Into<String>,
        reason: impl Into<String>,
        ttl_secs: u64,
    ) -> ResumeToken {
        self.resume_tokens.issue(device_id, reason, ttl_secs)
    }

    /// Verify and consume a one-time resume token and unpause control.
    pub async fn resume_with_token(&self, token: &str, device_id: &str) -> CoreResult<Value> {
        let reason = self.resume_tokens.verify_and_consume(token, device_id)?;
        self.policy.set_paused(false, None);
        self.takeover_guard.on_handback();
        Ok(serde_json::json!({
            "ok": true,
            "paused": false,
            "resumed_reason": reason,
            "requires_fresh_observe": true,
        }))
    }

    /// Clear all secondary/legacy latch files (`kill_switch.json`, `estop.json`,
    /// `session_taint.json`, and `hid-quarantine/*.quarantine.json`) so a single
    /// `agent-iphone resume` (or `agent-iphone stop --clear`) always restores control.
    pub fn clear_legacy_locks(&self) {
        self.kill_switch.reset();
        let _ = self.control_lock.clear_estop();
        if let Some(ref global_lock) = self.global_control_lock {
            let _ = global_lock.clear_estop();
        }
        let devices_dir = self.base_runtime_dir.join("devices");
        if let Ok(entries) = std::fs::read_dir(&devices_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    let _ = std::fs::remove_file(path.join("device-control").join("estop.json"));
                    let _ = std::fs::remove_file(path.join("mock-control").join("estop.json"));
                    let _ = std::fs::remove_file(path.join(SESSION_TAINT_FILENAME));
                }
            }
        }
        let _ = self.taint.clear_taint(true);
        if let Ok(entries) = std::fs::read_dir(self.quarantine.root_dir()) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.ends_with(".quarantine.json"))
                {
                    let _ = std::fs::remove_file(path);
                }
            }
        }
    }

    /// Local human operator CLI resume guarded by process-tree anti-self-approval.
    pub async fn resume_local_operator(&self) -> CoreResult<Value> {
        verify_current_process_not_agent_descendant_in_dir(None, Some(&self.base_runtime_dir))?;
        self.policy.set_paused(false, None);
        self.clear_legacy_locks();
        self.takeover_guard.on_handback();
        Ok(serde_json::json!({
            "ok": true,
            "paused": false,
            "requires_fresh_observe": true,
        }))
    }

    fn verify_ipc_peer_is_operator(&self, peer: Option<PeerCredentials>) -> CoreResult<()> {
        let Some(creds) = peer else {
            return Err(CoreError::coded(
                "PEER_CREDENTIALS_UNAVAILABLE",
                "Operator RPC denied: kernel peer credentials are unavailable on this IPC transport.",
            ));
        };
        if let Some(want_uid) = self.operator_uid {
            if creds.uid != Some(want_uid) {
                return Err(CoreError::with_details(
                    "UID_NOT_AUTHORIZED",
                    format!(
                        "Operator RPC denied: peer UID {:?} does not match configured operator UID {want_uid}.",
                        creds.uid
                    ),
                    Some("Execute operator recovery/approval commands from the authorized operator account.".into()),
                    serde_json::json!({
                        "expected_uid": want_uid,
                        "peer_uid": creds.uid,
                    }),
                ));
            }
        } else if creds.pid.is_none() {
            return Err(CoreError::coded(
                "PEER_CREDENTIALS_UNAVAILABLE",
                "Operator RPC denied: peer PID is unavailable and no --operator-uid is configured.",
            ));
        }
        if let Some(peer_pid) = creds.pid {
            verify_not_agent_descendant_in_dir(peer_pid, None, Some(&self.base_runtime_dir))?;
        }
        Ok(())
    }

    fn current_lease_binding_id(&self, _session_key: Option<&str>) -> String {
        self.control_lock
            .active_lease_snapshot()
            .ok()
            .flatten()
            .map(|l| format!("{}:epoch-{}", l.owner_hash, l.control_epoch))
            .unwrap_or_else(|| "unlocked".to_string())
    }

    fn strip_transient_approval_fields(raw: &Value) -> Value {
        let mut cloned = raw.clone();
        if let Some(obj) = cloned.as_object_mut() {
            obj.remove("approval_card_id");
            obj.remove("request_id");
            obj.remove("confirm_risky");
            obj.remove("require_human_approval");
            obj.remove("require_passkey");
            obj.retain(|_, v| !v.is_null());
        }
        cloned
    }

    /// Issue a real single-use `ApprovalBroker` card for a Commit-Guard-gated VLM pilot action (`B1`).
    pub(crate) async fn request_pilot_commit_approval(
        &self,
        req: &PhoneAction,
        action_verb: &str,
        target_label: &str,
        require_passkey: bool,
    ) -> CoreError {
        let session_id = req.session_key.as_deref().unwrap_or("default");
        let device_id = self.resolve_device_udid().await;
        let lease_id = self.current_lease_binding_id(req.session_key.as_deref());
        let raw_args = serde_json::to_value(req).unwrap_or_else(|_| Value::Object(Map::new()));
        let canonical_args = Self::strip_transient_approval_fields(&raw_args);
        let normalized_verb = normalize_action_name(action_verb);
        let summary = format!(
            "pilot commit-guard: {normalized_verb} on {target_label:?} requires human confirmation"
        );
        let effective_passkey = require_passkey
            || self.approval_broker.always_require_passkey()
            || crate::approval::task_force_require_passkey();
        let card = match self.approval_broker.find_or_request_approval_checked(
            session_id,
            device_id,
            lease_id,
            normalized_verb,
            &canonical_args,
            summary,
            None,
            effective_passkey,
        ) {
            Ok(c) => c,
            Err(store_err) => return store_err,
        };
        CoreError::with_details(
            "APPROVAL_REQUIRED",
            format!(
                "Pilot Commit-Guard paused {action_verb} on {target_label:?} pending human approval card_id={:?}",
                card.card_id
            ),
            Some(format!(
                "Approve out-of-band via `agent-iphone approve {} --decision allow_once` or the `serve-mirror` UI, then retry with `approval_card_id: {:?}`.",
                card.card_id, card.card_id
            )),
            serde_json::json!({
                "approval_card_id": card.card_id,
                "binding_digest": card.binding_digest,
                "expires_at_ms": card.expires_at_ms,
                "requires_passkey": card.requires_passkey,
                "pilot_commit_guard": true,
            }),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn issue_approval_card_for_error(
        &self,
        session_id: &str,
        device_id: &str,
        lease_id: &str,
        tool: &str,
        canonical_args: &Value,
        require_human: bool,
        err: CoreError,
    ) -> CoreError {
        if err.code() != "APPROVAL_REQUIRED" {
            return err;
        }
        let summary = format!("{tool}: {err}");
        let card = match self.approval_broker.find_or_request_approval_checked(
            session_id,
            device_id,
            lease_id,
            tool,
            canonical_args,
            summary,
            None,
            false,
        ) {
            Ok(c) => c,
            Err(store_err) => return store_err,
        };
        CoreError::with_details(
            "APPROVAL_REQUIRED",
            format!("{err} (pending human approval card_id={:?})", card.card_id),
            Some(format!(
                "Approve out-of-band via `agent-iphone approve {} --decision allow_once` or the `serve-mirror` UI, then retry with `approval_card_id: {:?}`.",
                card.card_id, card.card_id
            )),
            serde_json::json!({
                "approval_card_id": card.card_id,
                "binding_digest": card.binding_digest,
                "expires_at_ms": card.expires_at_ms,
                "require_human_approval": self.policy.require_human_approval || require_human,
            }),
        )
    }

    /// Retrieve device crash reports via AFC (`CrashReports`).
    pub async fn crashes(&self, limit: usize) -> CoreResult<Value> {
        let udid = {
            let st = self.state.lock().await;
            st.last_udid.clone()
        };
        self.backend.crashes(udid.as_deref(), limit).await
    }

    /// Retrieve device crash reports with process/retired filtering applied BEFORE `limit` truncation.
    pub async fn crashes_filtered(
        &self,
        limit: usize,
        process: Option<&str>,
        include_retired: bool,
    ) -> CoreResult<Value> {
        let udid = {
            let st = self.state.lock().await;
            st.last_udid.clone()
        };
        let proc_filter = process.map(str::trim).filter(|s| !s.is_empty());
        let mut resp = self
            .backend
            .crashes_filtered(udid.as_deref(), limit, proc_filter, include_retired)
            .await?;
        let proc_lower = proc_filter.map(str::to_ascii_lowercase);
        if let Some(obj) = resp.as_object_mut() {
            let array_key = if obj.get("reports").is_some_and(Value::is_array) {
                Some("reports")
            } else if obj.get("crashes").is_some_and(Value::is_array) {
                Some("crashes")
            } else {
                None
            };
            if let Some(key) = array_key
                && let Some(crashes_arr) = obj.get_mut(key).and_then(Value::as_array_mut)
            {
                crashes_arr.retain(|item| {
                    if !include_retired {
                        let retired =
                            item.get("retired")
                                .and_then(Value::as_bool)
                                .unwrap_or_else(|| {
                                    item.get("path")
                                        .or_else(|| item.get("filename"))
                                        .and_then(Value::as_str)
                                        .is_some_and(|p| {
                                            p.contains("/Retired/") || p.starts_with("Retired/")
                                        })
                                });
                        if retired {
                            return false;
                        }
                    }
                    if let Some(ref needle) = proc_lower {
                        let proc_name = item
                            .get("process_name")
                            .or_else(|| item.get("process"))
                            .or_else(|| item.get("name"))
                            .or_else(|| item.get("filename"))
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_ascii_lowercase();
                        if !proc_name.contains(needle) {
                            return false;
                        }
                    }
                    true
                });
                if crashes_arr.len() > limit {
                    crashes_arr.truncate(limit);
                }
                let final_len = crashes_arr.len();
                obj.insert("count".into(), Value::Number(final_len.into()));
            }
            if let Some(p) = proc_filter {
                obj.insert("process_filter".into(), Value::String(p.to_string()));
            }
            obj.insert("include_retired".into(), Value::Bool(include_retired));
        }
        Ok(resp)
    }

    /// Zero-touch secret injection: resolves a `SecretHandle` via the configured
    /// `SecretProvider` into a `ZeroizingSecret` and types it directly without
    /// ever returning or logging the secret plaintext.
    pub async fn fill_secret(&self, req: &FillSecretRequest) -> CoreResult<Value> {
        self.check_admitted_async(req.session_key.as_deref())
            .await?;

        // 1. Resolve target device UDID.
        let udid = self.resolve_device_udid().await;

        // 2. Cross-process pause reconciliation + Human Takeover / Handback guard.
        self.reconcile_takeover_guard();
        self.takeover_guard.check_mutating_action("fill_secret")?;

        // 4. Session taint guard.
        self.taint.check_mutating_allowed("fill_secret")?;

        // 5. Resolve actual live/cached foreground bundle ID and AX elements.
        let (foreground_bundle, cached_ax_elements) = self.resolve_foreground_context().await;

        // 6. Hidden secure keypad guard.
        if !cached_ax_elements.is_empty() {
            detect_hidden_secure_keypad(&cached_ax_elements)?;
        }

        let audit_params = serde_json::json!({
            "handle": req.handle.redacted_tag(),
            "clear": req.clear,
            "submit": req.submit,
        });
        // 7. Run non-approval pre-flight policy checks BEFORE consuming any single-use `approval_card_id`.
        let (paused, pause_reason) = self.policy.is_paused();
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
                serde_json::json!({ "action": "fill_secret", "pause_reason": pause_reason }),
            ));
        }
        if !self.policy.allow_control {
            return Err(CoreError::coded(
                "CONTROL_DISABLED",
                "Action \"fill_secret\" blocked: running in read-only mode. Pass --allow-control.",
            ));
        }

        let require_human = self.policy.require_human_approval || req.require_human_approval;
        let session_id = req.session_key.as_deref().unwrap_or("default");
        let lease_id = self.current_lease_binding_id(req.session_key.as_deref());
        let has_card = req
            .approval_card_id
            .as_deref()
            .map(str::trim)
            .is_some_and(|s| !s.is_empty());
        if has_card {
            // Validate rate-limit, regex rules, and params BEFORE consuming single-use `AllowOnce` card.
            let _ = self.policy.check_action(
                "fill_secret",
                &audit_params,
                foreground_bundle.as_deref(),
                true,
                false,
            )?;
        }
        let mut human_approved = self
            .approval_broker
            .check_preapproved(session_id, &udid, "fill_secret")
            .is_some();
        if let Some(card_id) = req
            .approval_card_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            match self.approval_broker.enforce_approval(
                card_id,
                session_id,
                &udid,
                &lease_id,
                "fill_secret",
                &audit_params,
            ) {
                Ok(_) => human_approved = true,
                Err(err) => {
                    if err.code() == "APPROVAL_TAKEOVER" {
                        self.policy.set_paused(
                            true,
                            Some("operator selected TakeOver on approval card".into()),
                        );
                        self.takeover_guard.on_takeover();
                    }
                    return Err(err);
                }
            }
        }
        if require_human && !human_approved {
            let base_err = CoreError::coded(
                "APPROVAL_REQUIRED",
                format!(
                    "fill_secret ({}) requires out-of-band human operator approval (--require-human-approval).",
                    req.handle.redacted_tag()
                ),
            );
            return Err(self.issue_approval_card_for_error(
                session_id,
                &udid,
                &lease_id,
                "fill_secret",
                &audit_params,
                require_human,
                base_err,
            ));
        }
        let method = req
            .type_method
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("hid");
        if !method.eq_ignore_ascii_case("hid") {
            return Err(CoreError::with_details(
                "POLICY_REFUSED",
                format!(
                    "fill_secret refuses type_method {method:?}: secrets must be injected via HID only (never clipboard/pasteboard)."
                ),
                Some("Omit `type_method` or set `type_method` to \"hid\".".into()),
                serde_json::json!({ "action": "fill_secret", "type_method": method }),
            ));
        }
        if !self.policy.dry_run {
            self.ensure_input_unlocked("fill_secret", false).await?;
        }
        let decision = self.policy.check_action(
            "fill_secret",
            &audit_params,
            foreground_bundle.as_deref(),
            human_approved,
            has_card,
        )?;
        let secret = self.secret_provider.resolve(&req.handle).await?;
        let text = secret.as_str()?;
        let mut clipboard_restore_warning: Option<String> = None;
        if !decision.dry_run {
            self.touch_hid_stream_activity().await;
            let res = self
                .backend
                .type_text_detailed(text, "hid", req.clear, req.submit)
                .await;
            self.touch_hid_stream_activity().await;
            drop(secret);
            match res {
                Ok((_, restore_warn)) => {
                    clipboard_restore_warning = restore_warn;
                    self.invalidate_cached_observation().await;
                    self.journal.record(
                        "fill_secret",
                        None,
                        ActionEffect::Done,
                        req.handle.redacted_tag(),
                        None,
                        None,
                    );
                }
                Err(err) => {
                    let effect = classify_error_effect(&err, true);
                    let entry = self.journal.record(
                        "fill_secret",
                        None,
                        effect,
                        req.handle.redacted_tag(),
                        Some(err.code().to_string()),
                        None,
                    );
                    if effect.is_unknown() {
                        self.taint.mark_tainted(
                            format!("fill_secret failed: {}", err.code()),
                            Some(entry.id),
                        );
                    }
                    return Err(err);
                }
            }
        }
        let mut resp = serde_json::json!({
            "ok": true,
            "action": "fill_secret",
            "dry_run": decision.dry_run,
            "handle": req.handle.redacted_tag(),
        });
        if let Some(warn) = clipboard_restore_warning
            && let Some(obj) = resp.as_object_mut()
        {
            obj.insert("clipboard_restore_warning".into(), Value::String(warn));
        }
        Ok(resp)
    }

    /// Unlock with an operator-held numeric passcode on a Home button (Touch ID) model:
    /// wake, click Home for the authentication sheet, open the keypad, tap the digits once
    /// and confirm. A rejected passcode is reported and never retried, because repeated
    /// failures disable the iPhone.
    pub async fn unlock_with_passcode(&self, req: &UnlockRequest) -> CoreResult<Value> {
        self.check_admitted_async(req.session_key.as_deref())
            .await?;
        let _udid = self.resolve_device_udid().await;
        self.reconcile_takeover_guard();
        self.takeover_guard.check_mutating_action("unlock")?;
        self.taint.check_mutating_allowed("unlock")?;
        if self.policy.is_paused().0 {
            return Err(CoreError::coded(
                "PAUSED_BY_HUMAN",
                "Agent control is paused for human takeover; unlock is refused.",
            ));
        }
        if !self.policy.allow_control {
            return Err(CoreError::coded(
                "CONTROL_DISABLED",
                "Action \"unlock\" blocked: running in read-only mode. Pass --allow-control.",
            ));
        }
        if self.policy.require_human_approval {
            return Err(CoreError::coded(
                "APPROVAL_REQUIRED",
                "unlock has no approval card flow; run it without --require-human-approval.",
            ));
        }
        if self.policy.dry_run {
            self.journal.record(
                "unlock",
                None,
                ActionEffect::Done,
                format!("dry_run:{}", req.passcode.redacted_tag()),
                None,
                None,
            );
            return Ok(serde_json::json!({
                "ok": true,
                "action": "unlock",
                "dry_run": true,
            }));
        }

        let mut screen = self.read_unlock_screen().await?;
        if !shows_lock_ui(&screen) {
            return Ok(
                serde_json::json!({ "ok": true, "action": "unlock", "already_unlocked": true }),
            );
        }
        if passcode_keypad(&screen).is_none() && use_passcode_button(&screen).is_none() {
            self.backend
                .press_button(HardwareButton::Home, WAKE_PRESS_MS)
                .await?;
            tokio::time::sleep(WAKE_SETTLE).await;
            self.backend
                .press_button(
                    HardwareButton::Home,
                    HardwareButton::Home.default_press_ms(),
                )
                .await?;
            screen = self
                .wait_for_unlock_screen(PROMPT_TIMEOUT, |s| {
                    passcode_keypad(s).is_some() || use_passcode_button(s).is_some()
                })
                .await
                .ok_or_else(|| {
                    CoreError::with_hint(
                        "UNLOCK_PROMPT_NOT_SHOWN",
                        "the Home click raised no authentication sheet",
                        "unlock is verified on Home button (Touch ID) models only; unlock others by hand or with tap/swipe --allow-while-locked.",
                    )
                })?;
        }
        let geom = self.ensure_geometry().await?;
        if passcode_keypad(&screen).is_none()
            && let Some((x, y)) = use_passcode_button(&screen).and_then(frame_centre)
        {
            let (hx, hy) = to_oriented_hid_point(x, y, CoordinateSpace::Point, Some(&geom))?;
            self.backend.tap(hx, hy).await?;
            screen = self
                .wait_for_unlock_screen(PROMPT_TIMEOUT, |s| passcode_keypad(s).is_some())
                .await
                .ok_or_else(|| {
                    CoreError::coded(
                        "UNLOCK_PROMPT_NOT_SHOWN",
                        "the passcode keypad did not open",
                    )
                })?;
        }
        let keypad = passcode_keypad(&screen).ok_or_else(|| {
            CoreError::coded(
                "UNLOCK_PROMPT_NOT_SHOWN",
                "the passcode keypad did not open",
            )
        })?;

        let secret = self.secret_provider.resolve(&req.passcode).await?;
        let taps = passcode_digits(secret.as_str()?)?
            .into_iter()
            .map(|digit| {
                let (x, y) = keypad[digit];
                to_oriented_hid_point(x, y, CoordinateSpace::Point, Some(&geom))
            })
            .collect::<Result<Vec<_>, _>>()?;
        drop(secret);
        self.touch_hid_stream_activity().await;
        for (i, (hx, hy)) in taps.into_iter().enumerate() {
            if i > 0 {
                tokio::time::sleep(DIGIT_INTERVAL).await;
            }
            if let Err(err) = self.backend.tap(hx, hy).await {
                let effect = classify_error_effect(&err, true);
                let entry = self.journal.record(
                    "unlock",
                    None,
                    effect,
                    req.passcode.redacted_tag(),
                    Some(err.code().to_string()),
                    None,
                );
                if effect.is_unknown() {
                    self.taint
                        .mark_tainted(format!("unlock failed: {}", err.code()), Some(entry.id));
                }
                return Err(err);
            }
        }
        self.touch_hid_stream_activity().await;
        self.invalidate_cached_observation().await;
        self.journal.record(
            "unlock",
            None,
            ActionEffect::Done,
            req.passcode.redacted_tag(),
            None,
            None,
        );

        // A reading taken mid-transition can come back nearly empty, so the lock UI must be
        // gone from two readings in a row.
        let mut clear_readings = 0;
        let confirmed = self
            .wait_for_unlock_screen(CONFIRM_TIMEOUT, |s| {
                clear_readings = if shows_lock_ui(s) {
                    0
                } else {
                    clear_readings + 1
                };
                clear_readings >= 2
            })
            .await
            .is_some();
        if confirmed {
            return Ok(serde_json::json!({
                "ok": true,
                "action": "unlock",
                "unlocked": true,
                "handle": req.passcode.redacted_tag(),
            }));
        }
        if passcode_keypad(&self.read_unlock_screen().await?).is_some() {
            return Err(CoreError::with_hint(
                "PASSCODE_REJECTED",
                "the keypad is still showing after the passcode",
                "Check the passcode. unlock never retries: repeated failures disable the iPhone.",
            ));
        }
        Err(CoreError::coded(
            "UNLOCK_UNCONFIRMED",
            "the passcode was typed but the lock screen did not clear",
        ))
    }

    async fn read_unlock_screen(&self) -> CoreResult<AxScreen> {
        Ok(self
            .backend
            .read_ax(Some(Duration::ZERO), false, false, false)
            .await?
            .1)
    }

    async fn wait_for_unlock_screen(
        &self,
        timeout: Duration,
        mut ready: impl FnMut(&AxScreen) -> bool,
    ) -> Option<AxScreen> {
        let deadline = Instant::now() + timeout;
        loop {
            if let Ok(screen) = self.read_unlock_screen().await
                && ready(&screen)
            {
                return Some(screen);
            }
            if Instant::now() >= deadline {
                return None;
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    }

    pub fn platform(&self) -> &'static str {
        self.backend.platform()
    }

    /// List available devices over USB, tunneld, and saved Wi-Fi config.
    pub async fn devices(&self) -> CoreResult<Vec<DiscoveredDevice>> {
        self.backend.list_devices().await
    }

    /// List available devices and optionally probe LAN multicast mDNS (`_apple-mobdev2._tcp` /
    /// `_remotepairing._tcp`).
    pub async fn devices_with_options(&self, include_mdns: bool) -> CoreResult<Value> {
        let (devs, mdns) = self.backend.list_devices_with_mdns(include_mdns).await?;
        if include_mdns {
            Ok(serde_json::json!({
                "ok": true,
                "count": devs.len(),
                "devices": devs,
                "mdns_count": mdns.len(),
                "mdns_services": mdns,
            }))
        } else {
            Ok(serde_json::json!({
                "ok": true,
                "count": devs.len(),
                "devices": devs,
            }))
        }
    }

    async fn validate_webview_target(&self, app_id_opt: Option<&str>) -> CoreResult<()> {
        if let Ok((apps, _targets)) = self.backend.webview_list().await {
            if app_id_opt.is_none() && apps.len() > 1 {
                return Err(CoreError::coded(
                    "AMBIGUOUS_WEBVIEW_TARGET",
                    format!(
                        "Multiple inspectable WebView applications ({}) are active; specify an explicit app_id or identifier ('<app_id>:<page_id>').",
                        apps.len()
                    ),
                ));
            }
            if let Some(want) = app_id_opt {
                let matched_any = apps
                    .iter()
                    .any(|app| app.app_id == want || app.bundle_id.eq_ignore_ascii_case(want));
                if !matched_any {
                    return Err(CoreError::coded(
                        "WEBVIEW_TARGET_NOT_FOUND",
                        format!("No inspectable WebView application matched target {want:?}."),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Deep WebView inspection (`"dom"`, `"console"`, `"network"`).
    pub async fn webview_inspect_rich(
        &self,
        mode: &str,
        bundle_id: Option<&str>,
        arg: Option<&str>,
        collect_ms: u64,
    ) -> CoreResult<Value> {
        let normalized = mode.trim().to_ascii_lowercase();
        if !matches!(normalized.as_str(), "dom" | "console" | "network") {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                format!(
                    "unsupported webview inspect mode {mode:?}; expected dom, console, or network"
                ),
            ));
        }
        let target_app = bundle_id.map(str::trim).filter(|s| !s.is_empty());
        self.validate_webview_target(target_app).await?;
        let raw = self
            .backend
            .webview_inspect_rich(&normalized, target_app, arg, collect_ms)
            .await?;
        Ok(redact_json_for_logging(&raw))
    }

    /// Enumerate inspectable Safari / `WKWebView` targets (read-only), run deep inspection
    /// (`dom`, `console`, `network`), or evaluate JavaScript (mutating, routed through
    /// `act(action="webview_eval")` safety gates).
    pub async fn webview(
        &self,
        action: &str,
        app_id: Option<&str>,
        page_id: Option<u64>,
        expression: Option<&str>,
        await_promise: bool,
        session_key: Option<&str>,
    ) -> CoreResult<Value> {
        match action.trim().to_ascii_lowercase().as_str() {
            "list" | "targets" | "" => {
                let (apps, targets) = self.backend.webview_list().await?;
                Ok(serde_json::json!({
                    "ok": true,
                    "action": "list",
                    "app_count": apps.len(),
                    "apps": apps,
                    "count": targets.len(),
                    "targets": targets,
                }))
            }
            "eval" | "evaluate" => {
                let target_ident = match (app_id.filter(|s| !s.trim().is_empty()), page_id) {
                    (Some(a), Some(p)) => Some(format!("{a}:{p}")),
                    (Some(a), None) => Some(a.to_string()),
                    (None, Some(p)) => Some(format!(":{p}")),
                    (None, None) => None,
                };
                Box::pin(self.act(&PhoneAction {
                    action: Some("webview_eval".into()),
                    identifier: target_ident,
                    text: expression.map(ToString::to_string),
                    exact: !await_promise,
                    session_key: session_key.map(ToString::to_string),
                    ..Default::default()
                }))
                .await
            }
            mode @ ("dom" | "console" | "network") => {
                let collect_ms = page_id.filter(|&v| v > 0).unwrap_or(1500);
                self.webview_inspect_rich(mode, app_id, expression, collect_ms)
                    .await
            }
            other => Err(CoreError::coded(
                "INVALID_PARAMS",
                format!(
                    "unsupported webview action {other:?}; expected 'list', 'eval', 'dom', 'console', or 'network'"
                ),
            )),
        }
    }

    /// Inspect host & backend capabilities.
    pub async fn capabilities(&self) -> Value {
        let tess = detect_tesseract_info(None);
        let vision = detect_vision_info(None);
        let apple_vision = AppleVisionEngine::new().is_available();
        let last_obs = self
            .state
            .lock()
            .await
            .last_observation
            .as_ref()
            .map(|o| o.observation_id.clone());
        let (paused, pause_reason) = self.policy.is_paused();
        let driver_caps =
            PhoneBackendDriverAdapter::from_backend(Arc::clone(&self.backend)).capabilities();

        serde_json::json!({
            "ok": true,
            "platform": self.backend.platform(),
            "implementation": "rust",
            "version": env!("CARGO_PKG_VERSION"),
            "control_enabled": self.policy.allow_control,
            "dry_run": self.policy.dry_run,
            "paused": paused,
            "pause_reason": pause_reason,
            "stale_screen_guard": true,
            "last_observation_id": last_obs,
            "driver_capabilities": driver_caps,
            "kill_switch": self.kill_switch_status(),
            "transport_routing": {
                "ios_27_plus": TransportStrategy::select_for_ios_version(27, 0),
                "ios_17_to_26": TransportStrategy::select_for_ios_version(18, 0),
            },
            "ocr": {
                "apple_vision_available": apple_vision,
                "tesseract_available": tess.available,
                "tesseract_languages": tess.languages,
                "onnx_vision": vision,
            },
            "features": {
                "screencapture": true,
                "display_stream": true,
                "hid_touch": true,
                "pasteboard_ime_typing": true,
                "pasteboard_dual_pool": true,
                "remote_ax": true,
                "row_anchor_refs": true,
                "closed_loop_slider": true,
                "webview_cdp": true,
                "wifi_mdns_discovery": true,
                "tailnet_wan": true,
                "wda_fallback": true,
                "hevc_mp4_no_ffmpeg": true,
                "quickjs_scripting": cfg!(feature = "scripting"),
                "ios27_3_safe_lockstate": true,
                "control_lock_wait": true,
                "wait_ready": true,
            }
        })
    }

    /// Inspect connected physical device status (with iOS 27.3 safe `locked: Option<bool>`).
    pub async fn status(&self) -> CoreResult<Value> {
        self.heal_orphaned_display_stream_if_needed().await;
        let info = self.backend.status().await?;
        if !info.udid.trim().is_empty() {
            let mut primary = self.primary_udid.write().unwrap_or_else(|e| e.into_inner());
            if primary.is_none() {
                *primary = Some(info.udid.trim().to_string());
            }
            self.trajectory
                .set_device_id(Some(info.udid.trim().to_string()));
        }
        if let (Some(w), Some(h)) = (info.screen_width, info.screen_height) {
            let scale = info
                .scale
                .unwrap_or(if w.min(h) >= 1000 { 3.0 } else { 2.0 });
            if let Ok(geom) = ScreenGeometry::new(w, h, info.orientation.as_canonical_str(), scale)
            {
                let mut st = self.state.lock().await;
                if st.last_geometry.is_none() {
                    st.last_geometry = Some(geom);
                }
            }
        }
        let st = self.state.lock().await;
        let last_obs_id = st
            .last_observation
            .as_ref()
            .map(|o| o.observation_id.clone());
        let keep_awake_active = st.keep_awake_task.is_some();
        drop(st);

        let mut val = serde_json::to_value(&info)?;
        if let Some(obj) = val.as_object_mut() {
            obj.insert("ok".into(), Value::Bool(true));
            obj.insert(
                "control_enabled".into(),
                Value::Bool(self.policy.allow_control),
            );
            obj.insert("keep_awake_active".into(), Value::Bool(keep_awake_active));
            let traj = self.trajectory.status();
            obj.insert(
                "trajectory_capture_enabled".into(),
                Value::Bool(traj.enabled),
            );
            if let Some(sid) = traj.active_session_id {
                obj.insert("trajectory_session_id".into(), Value::String(sid));
            }
            if let Some(id) = last_obs_id {
                obj.insert("last_observation_id".into(), Value::String(id));
            }
            obj.insert(
                "device".into(),
                serde_json::json!({
                    "tunnel_mode": info.transport,
                    "udid": info.udid,
                    "ios_version": info.ios_version,
                    "product_type": info.product_type,
                    "device_name": info.device_name,
                }),
            );
        }
        Ok(val)
    }

    /// Inspect, acquire/renew, or release the exclusive control lock.
    ///
    /// - `acquire`: starts non-intrusive 12s IndigoHID screen keep-awake.
    /// - `release` (`end_keep_awake=false`, default): frees lock AND sleeps DisplayService/HID
    ///   (restoring iOS software keyboard & Camera) while keeping screen keep-awake active.
    /// - `release` (`end_keep_awake=true`): ALSO stops screen keep-awake so normal Auto-Lock resumes.
    pub async fn control_lock(
        &self,
        operation: &str,
        session_key: Option<&str>,
        owner: Option<&str>,
        reason: Option<&str>,
        ttl: Option<u64>,
        end_keep_awake: bool,
    ) -> CoreResult<ControlLockResponse> {
        self.control_lock_with_process(
            operation,
            session_key,
            owner,
            reason,
            ttl,
            end_keep_awake,
            None,
        )
        .await
    }

    /// Like [`Self::control_lock`], optionally stamping a long-lived `owner_process` on `acquire`
    /// so dead MCP servers have their locks reclaimed immediately.
    #[allow(clippy::too_many_arguments)]
    pub async fn control_lock_with_process(
        &self,
        operation: &str,
        session_key: Option<&str>,
        owner: Option<&str>,
        reason: Option<&str>,
        ttl: Option<u64>,
        end_keep_awake: bool,
        owner_process: Option<ProcessIdentity>,
    ) -> CoreResult<ControlLockResponse> {
        let op = operation.trim().to_ascii_lowercase();
        if op == "acquire" && !self.policy.allow_control {
            return Err(CoreError::coded(
                "CONTROL_DISABLED",
                "Acquiring device control requires --allow-control.",
            ));
        }
        let had_waiters = op == "release" && self.control_lock.has_waiters();
        let pre_op_owned_release = op == "release"
            && self
                .control_lock
                .status(session_key)
                .ok()
                .flatten()
                .is_some_and(|l| l.mine);
        let pre_op_snap =
            if matches!(op.as_str(), "acquire" | "release") && self.trajectory.is_enabled() {
                self.control_lock.active_lease_snapshot().ok().flatten()
            } else {
                None
            };
        let mut resp = self.control_lock.change_with_process(
            &op,
            session_key,
            owner,
            reason,
            ttl,
            owner_process,
        )?;
        if op == "acquire" {
            self.ensure_keep_awake_running().await;
            resp.keep_awake_active = Some(true);
            if self.trajectory.is_enabled()
                && let Ok(Some(snap)) = self.control_lock.active_lease_snapshot()
            {
                let ctx = current_call_context();
                self.trajectory
                    .on_lock_acquired_with_prev(&snap, pre_op_snap.as_ref(), ctx.source);
            }
        } else if op == "release" {
            if let Some(ref snap) = pre_op_snap
                && pre_op_owned_release
            {
                self.trajectory.on_lock_ended_for(
                    &snap.owner_hash,
                    snap.control_epoch,
                    "released",
                    "completed",
                );
            } else if self.trajectory.is_enabled() {
                let snap = self.control_lock.active_lease_snapshot().ok().flatten();
                let halted = self.trajectory_halted_reason();
                self.trajectory.check_lease_expiry(snap.as_ref(), halted);
            }
            if !pre_op_owned_release {
                // Idempotent release when caller did not own an active lease: never tear down
                // DisplayService/HID or `keep_awake`.
                let active = self.state.lock().await.keep_awake_task.is_some();
                resp.keep_awake_active = Some(active);
            } else {
                // Skip tearing down DisplayService/HID when a FIFO waiter is immediately taking over
                // (or has already acquired the lease) so release never blocks or disrupts handoff.
                let handoff_active =
                    had_waiters || self.control_lock.status(None).ok().flatten().is_some();
                if !handoff_active {
                    self.sleep_hid_and_display_and_mark().await;
                }
                if end_keep_awake {
                    self.stop_keep_awake().await;
                    resp.keep_awake_active = Some(false);
                } else {
                    let active = self.state.lock().await.keep_awake_task.is_some();
                    resp.keep_awake_active = Some(active);
                }
            }
        } else {
            if self.trajectory.is_enabled() {
                let snap = self.control_lock.active_lease_snapshot().ok().flatten();
                let halted = self.trajectory_halted_reason();
                self.trajectory.check_lease_expiry(snap.as_ref(), halted);
            }
            let active = self.state.lock().await.keep_awake_task.is_some();
            resp.keep_awake_active = Some(active);
        }
        Ok(resp)
    }

    /// Release the control lock if and only if it is currently held by `session_key`, sleeping
    /// DisplayService/HID and stopping keep-awake unless another FIFO waiter is taking over.
    pub async fn release_control_lock_if_owned(&self, session_key: &str) {
        let trimmed = session_key.trim();
        if trimmed.is_empty() {
            return;
        }
        if let Ok(Some(status)) = self.control_lock.status(Some(trimmed))
            && status.mine
        {
            let _ = self
                .control_lock("release", Some(trimmed), None, None, None, true)
                .await;
        }
    }

    /// Force-release any active control lock on behalf of a verified local human operator and
    /// immediately reset any active or stale `DisplayService` stream on the device.
    pub async fn force_release_control_lock_local_operator(
        &self,
        end_keep_awake: bool,
    ) -> CoreResult<ControlLockResponse> {
        let had_waiters = self.control_lock.has_waiters();
        let pre_release_snap = if self.trajectory.is_enabled() {
            self.control_lock.active_lease_snapshot().ok().flatten()
        } else {
            None
        };
        let mut resp = self.control_lock.force_release()?;
        if let Some(ref snap) = pre_release_snap {
            self.trajectory.on_lock_ended_for(
                &snap.owner_hash,
                snap.control_epoch,
                "force_released",
                "completed",
            );
        } else if self.trajectory.is_enabled() {
            let snap = self.control_lock.active_lease_snapshot().ok().flatten();
            let halted = self.trajectory_halted_reason();
            self.trajectory.check_lease_expiry(snap.as_ref(), halted);
        }
        let handoff_active = had_waiters || self.control_lock.status(None).ok().flatten().is_some();
        if !handoff_active {
            let _ = self.reset_display_stream().await;
        }
        if end_keep_awake {
            self.stop_keep_awake().await;
            resp.keep_awake_active = Some(false);
        } else {
            let active = self.state.lock().await.keep_awake_task.is_some();
            resp.keep_awake_active = Some(active);
        }
        Ok(resp)
    }

    /// Wait event-driven (FIFO) until the exclusive control lock is free (or already mine),
    /// optionally acquiring it atomically and engaging 12s screen keep-awake.
    pub async fn wait_control_lock(
        &self,
        opts: &WaitLockOptions,
    ) -> CoreResult<ControlLockWaitResponse> {
        self.wait_control_lock_with_process(opts, None).await
    }

    /// Like [`Self::wait_control_lock`], binding any auto-acquired lease to `owner_process`.
    pub async fn wait_control_lock_with_process(
        &self,
        opts: &WaitLockOptions,
        owner_process: Option<ProcessIdentity>,
    ) -> CoreResult<ControlLockWaitResponse> {
        if opts.auto_acquire && !self.policy.allow_control {
            return Err(CoreError::coded(
                "CONTROL_DISABLED",
                "Acquiring device control requires --allow-control.",
            ));
        }
        self.policy.check_action(
            "control_lock_wait",
            &serde_json::json!({
                "timeout": opts.timeout.unwrap_or(DEFAULT_WAIT_TIMEOUT),
                "interval": opts.interval.unwrap_or(DEFAULT_WAIT_INTERVAL),
                "auto_acquire": opts.auto_acquire,
            }),
            None,
            false,
            false,
        )?;
        let pre_wait_snap = if opts.auto_acquire && self.trajectory.is_enabled() {
            self.control_lock.active_lease_snapshot().ok().flatten()
        } else {
            None
        };
        let mut resp = self
            .control_lock
            .wait_with_process(opts, owner_process)
            .await?;
        if resp.ok && resp.acquired {
            self.ensure_keep_awake_running().await;
            resp.keep_awake_active = Some(true);
            if self.trajectory.is_enabled()
                && let Ok(Some(snap)) = self.control_lock.active_lease_snapshot()
            {
                let ctx = current_call_context();
                self.trajectory.on_lock_acquired_with_prev(
                    &snap,
                    pre_wait_snap.as_ref(),
                    ctx.source,
                );
            }
        }
        Ok(resp)
    }

    /// Resolve and cache the active device UDID for per-device quarantine and crash lookups.
    async fn resolve_device_udid(&self) -> String {
        if let Some(cached) = self.state.lock().await.last_udid.clone() {
            if self.global_control_lock.is_none() {
                let mut primary = self.primary_udid.write().unwrap_or_else(|e| e.into_inner());
                if primary.is_none() {
                    *primary = Some(cached.clone());
                }
            }
            return cached;
        }
        if let Ok(Ok(info)) =
            tokio::time::timeout(Duration::from_millis(500), self.backend.status()).await
        {
            let udid = info.udid.trim().to_string();
            if !udid.is_empty() {
                if self.global_control_lock.is_none() {
                    let mut primary = self.primary_udid.write().unwrap_or_else(|e| e.into_inner());
                    if primary.is_none() {
                        *primary = Some(udid.clone());
                    }
                }
                self.state.lock().await.last_udid = Some(udid.clone());
                self.trajectory.set_device_id(Some(udid.clone()));
                return udid;
            }
        }
        "default".to_string()
    }

    /// Resolve the actual foreground bundle ID and current/cached AX elements so
    /// Messenger Enter-to-send guard and hidden secure keypad detection run on
    /// every live `act()` call.
    async fn resolve_foreground_context(&self) -> (Option<String>, Vec<AxElement>) {
        let (fg, els, _) = self.resolve_foreground_context_detailed().await;
        (fg, els)
    }

    async fn resolve_foreground_context_detailed(&self) -> (Option<String>, Vec<AxElement>, bool) {
        if let Ok((_, screen)) = self
            .backend
            .probe_ax_fast(Some(Duration::from_millis(500)), Duration::from_millis(400))
            .await
        {
            let mut fg_bundle = screen.apps.iter().find_map(|a| {
                a.bundle_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string)
            });
            if fg_bundle.is_none() {
                let unresolved_pids: Vec<u32> = screen
                    .apps
                    .iter()
                    .filter_map(|a| (a.pid >= 0).then_some(a.pid as u32))
                    .collect();
                if !unresolved_pids.is_empty() {
                    {
                        let st = self.state.lock().await;
                        for app in &screen.apps {
                            if app.pid >= 0 {
                                let key = (
                                    app.pid as u32,
                                    app.name.as_deref().unwrap_or("").trim().to_string(),
                                );
                                if let Some(cached) = st.pid_bundle_cache.get(&key) {
                                    fg_bundle = Some(cached.clone());
                                    break;
                                }
                            }
                        }
                    }
                    if fg_bundle.is_none()
                        && let Ok(Ok(pid_map)) = tokio::time::timeout(
                            Duration::from_millis(400),
                            self.backend.resolve_process_bundle_ids(&unresolved_pids),
                        )
                        .await
                    {
                        let mut st = self.state.lock().await;
                        for app in &screen.apps {
                            if app.pid >= 0
                                && let Some(found) = pid_map.get(&(app.pid as u32))
                            {
                                let cleaned = found.trim().to_string();
                                if !cleaned.is_empty() {
                                    st.pid_bundle_cache.insert(
                                        (
                                            app.pid as u32,
                                            app.name.as_deref().unwrap_or("").trim().to_string(),
                                        ),
                                        cleaned.clone(),
                                    );
                                    if fg_bundle.is_none() {
                                        fg_bundle = Some(cleaned);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let elements = screen.elements;
            {
                let mut st = self.state.lock().await;
                if !elements.is_empty() {
                    st.last_ax_elements = elements.clone();
                }
                if fg_bundle.is_some() {
                    st.last_foreground_bundle = fg_bundle.clone();
                }
            }
            return (fg_bundle, elements, true);
        }

        let st = self.state.lock().await;
        (
            st.last_foreground_bundle.clone(),
            st.last_ax_elements.clone(),
            false,
        )
    }

    /// Read-only foreground settle verification after an uncertain `launch_app` (`openApp`)
    /// transport/timeout failure (`#6349`).
    ///
    /// Strictly read-only: NEVER re-dispatches `launch_app`. Confirms recovery only when the
    /// requested `target_bundle` is in front AND the device explicitly reports unlocked
    /// (`locked == Some(false)`).
    async fn verify_app_foreground_after_uncertain_launch(
        &self,
        target_bundle: &str,
        timeout: Duration,
        poll_interval: Duration,
    ) -> Option<(String, Option<u32>)> {
        let target = target_bundle.trim();
        if target.is_empty() || timeout.is_zero() {
            return None;
        }
        let deadline = Instant::now() + timeout;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return None;
            }
            let probe_budget = remaining.min(Duration::from_secs(2));
            let (apps, ax_locked, _) = self
                .inspect_foreground_apps_with_timeout(Some(Duration::ZERO), Some(probe_budget))
                .await;
            if !apps.is_empty() || ax_locked.is_some() {
                if ax_locked == Some(true) {
                    return None;
                }
                let matched = apps.iter().find_map(|entry| {
                    let bid = entry.get("bundle_id").and_then(Value::as_str)?.trim();
                    if bid.eq_ignore_ascii_case(target) {
                        let pid = entry
                            .get("pid")
                            .and_then(Value::as_u64)
                            .and_then(|p| u32::try_from(p).ok());
                        Some((bid.to_string(), pid))
                    } else {
                        None
                    }
                });
                if let Some(found) = matched {
                    // Require explicit unlocked confirmation (either AX lock classifier or backend status).
                    let unlocked = if ax_locked == Some(false) {
                        true
                    } else {
                        let status_budget = deadline
                            .saturating_duration_since(Instant::now())
                            .min(Duration::from_secs(1));
                        if status_budget.is_zero() {
                            false
                        } else {
                            matches!(
                                tokio::time::timeout(status_budget, self.backend.status()).await,
                                Ok(Ok(info)) if info.locked == Some(false)
                            )
                        }
                    };
                    if unlocked {
                        return Some(found);
                    }
                }
            }
            let sleep_for = deadline
                .saturating_duration_since(Instant::now())
                .min(poll_interval);
            if sleep_for.is_zero() {
                return None;
            }
            tokio::time::sleep(sleep_for).await;
        }
    }

    async fn inspect_foreground_apps(&self) -> (Vec<Value>, Option<bool>, Option<String>) {
        self.inspect_foreground_apps_with_timeout(Some(Duration::ZERO), None)
            .await
    }

    async fn inspect_foreground_apps_with_timeout(
        &self,
        max_age: Option<Duration>,
        ax_timeout: Option<Duration>,
    ) -> (Vec<Value>, Option<bool>, Option<String>) {
        let ax_res = match ax_timeout {
            Some(timeout) => self.backend.probe_ax_fast(max_age, timeout).await,
            None => self.backend.read_ax(max_age, false, false, false).await,
        };
        let screen = match ax_res {
            Ok((_, scr)) => scr,
            Err(err) => return (Vec::new(), None, Some(err.to_string())),
        };
        let ax_locked = classify_lock_from_ax(&screen);

        let mut entries: Vec<(Option<String>, Option<u32>, Option<String>)> = Vec::new();
        let mut unresolved_pids: Vec<u32> = Vec::new();
        {
            let st = self.state.lock().await;
            for app in &screen.apps {
                let name = app
                    .name
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string);
                let pid = if app.pid >= 0 {
                    Some(app.pid as u32)
                } else {
                    None
                };
                let mut bid = app
                    .bundle_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string);
                if bid.is_none() {
                    if let Some(p) = pid {
                        let key = (p, name.clone().unwrap_or_default());
                        if let Some(cached) = st.pid_bundle_cache.get(&key) {
                            bid = Some(cached.clone());
                        } else if !unresolved_pids.contains(&p) {
                            unresolved_pids.push(p);
                        }
                    }
                }
                if name.is_some() || pid.is_some() || bid.is_some() {
                    entries.push((name, pid, bid));
                }
            }
        }

        if !unresolved_pids.is_empty() {
            if let Ok(pid_map) = self
                .backend
                .resolve_process_bundle_ids(&unresolved_pids)
                .await
            {
                let mut st = self.state.lock().await;
                for (name, pid, bid) in &mut entries {
                    if bid.is_none() {
                        if let Some(p) = *pid {
                            if let Some(found) = pid_map.get(&p) {
                                let cleaned = found.trim().to_string();
                                if !cleaned.is_empty() {
                                    *bid = Some(cleaned.clone());
                                    st.pid_bundle_cache
                                        .insert((p, name.clone().unwrap_or_default()), cleaned);
                                }
                            }
                        }
                    }
                }
            }
        }

        if entries
            .iter()
            .any(|(name, _, bid)| bid.is_none() && name.is_some())
        {
            let need_refresh = {
                let st = self.state.lock().await;
                st.app_name_bundle_cache.is_empty()
                    || st
                        .app_name_cache_at
                        .is_none_or(|at| at.elapsed() > Duration::from_secs(60))
            };
            if need_refresh {
                if let Ok(installed) = self.backend.list_apps(true, true, None).await {
                    let mut map = HashMap::new();
                    for inst in installed {
                        let n = inst.name.trim().to_lowercase();
                        let b = inst.bundle_id.trim().to_string();
                        if !n.is_empty() && !b.is_empty() {
                            map.entry(n).or_insert(b);
                        }
                    }
                    if !map.is_empty() {
                        let mut st = self.state.lock().await;
                        st.app_name_bundle_cache = map;
                        st.app_name_cache_at = Some(Instant::now());
                    }
                }
            }
            let mut st = self.state.lock().await;
            for (name, pid, bid) in &mut entries {
                if bid.is_none() {
                    if let Some(n) = name.as_deref() {
                        if let Some(found) = st
                            .app_name_bundle_cache
                            .get(&n.trim().to_lowercase())
                            .cloned()
                        {
                            *bid = Some(found.clone());
                            if let Some(p) = *pid {
                                st.pid_bundle_cache.insert((p, n.to_string()), found);
                            }
                        }
                    }
                }
            }
        }

        let out = entries
            .into_iter()
            .map(|(name, pid, bid)| {
                let mut m = Map::new();
                if let Some(n) = name {
                    m.insert("name".into(), Value::String(n));
                }
                if let Some(p) = pid {
                    m.insert("pid".into(), Value::Number(p.into()));
                }
                if let Some(b) = bid {
                    m.insert("bundle_id".into(), Value::String(b));
                }
                Value::Object(m)
            })
            .collect();
        (out, ax_locked, None)
    }

    /// Wait without taking screenshots until the device is ready for control, optionally acquiring the lock.
    pub async fn wait_ready(&self, opts: &WaitReadyOptions) -> CoreResult<Value> {
        self.wait_ready_with_process(opts, None).await
    }

    pub async fn wait_ready_with_process(
        &self,
        opts: &WaitReadyOptions,
        owner_process: Option<ProcessIdentity>,
    ) -> CoreResult<Value> {
        let timeout_s = opts.timeout.unwrap_or(600.0);
        if !timeout_s.is_finite() || timeout_s <= 0.0 || timeout_s > MAX_WAIT_TIMEOUT {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                format!("timeout must be in (0, {MAX_WAIT_TIMEOUT}], got {timeout_s}"),
            ));
        }
        let interval_s = opts.interval.unwrap_or(2.0);
        if !interval_s.is_finite() || !(0.05..=60.0).contains(&interval_s) {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                format!("interval must be in [0.05, 60.0], got {interval_s}"),
            ));
        }

        let mut bundle_filters: Vec<String> = Vec::new();
        if let Some(ref single) = opts.gone_bundle_id {
            let trimmed = single.trim();
            if !trimmed.is_empty() {
                bundle_filters.push(trimmed.to_string());
            }
        }
        for item in &opts.gone_bundle_ids {
            let trimmed = item.trim();
            if !trimmed.is_empty() && !bundle_filters.iter().any(|x| x == trimmed) {
                bundle_filters.push(trimmed.to_string());
            }
        }
        let mut app_filters: Vec<String> = Vec::new();
        if let Some(ref single) = opts.gone_app {
            let trimmed = single.trim();
            if !trimmed.is_empty() {
                app_filters.push(trimmed.to_string());
            }
        }
        for item in &opts.gone_apps {
            let trimmed = item.trim();
            if !trimmed.is_empty() && !app_filters.iter().any(|x| x == trimmed) {
                app_filters.push(trimmed.to_string());
            }
        }

        if !(opts.wait_lock
            || opts.wait_unlocked
            || opts.wait_unpaused
            || !bundle_filters.is_empty()
            || !app_filters.is_empty())
        {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                "wait_ready requires at least one readiness condition.",
            ));
        }

        if opts.auto_acquire {
            if !self.policy.allow_control {
                return Err(CoreError::coded(
                    "CONTROL_DISABLED",
                    "Acquiring device control requires --allow-control.",
                ));
            }
            ControlLock::validate_acquire_params(
                opts.session_key.as_deref(),
                opts.owner.as_deref(),
                opts.reason.as_deref(),
                opts.ttl,
            )?;
        }

        self.policy.check_action(
            "wait_ready",
            &serde_json::json!({
                "timeout": timeout_s,
                "interval": interval_s,
                "wait_lock": opts.wait_lock,
                "wait_unlocked": opts.wait_unlocked,
                "wait_unpaused": opts.wait_unpaused,
                "gone_bundle_ids": bundle_filters,
                "gone_apps": app_filters,
                "auto_acquire": opts.auto_acquire,
            }),
            None,
            false,
            false,
        )?;

        let need_foreground = !bundle_filters.is_empty() || !app_filters.is_empty();
        let start = Instant::now();
        let mut checks: u64 = 0;
        let mut lock_waited_s = 0.0_f64;
        let mut last_lock = None;
        let mut last_locked: Option<bool> = None;
        let mut last_paused = self.policy.is_paused().0;
        let mut last_fg_apps: Vec<Value> = Vec::new();
        let mut last_fg_err: Option<String> = None;
        let mut last_gone_match: Option<Value> = None;
        let mut last_blocking: Vec<String>;
        let mut push_rx: Option<tokio::sync::broadcast::Receiver<DarwinPushEvent>> = None;

        let round3 = |v: f64| (v * 1000.0).round() / 1000.0;

        loop {
            let elapsed = start.elapsed().as_secs_f64();
            let remaining = timeout_s - elapsed;

            // Stage 1: passive event-driven lock wait while another session owns the lock.
            if opts.wait_lock {
                let cur_lock = self.control_lock.status(opts.session_key.as_deref())?;
                last_lock = cur_lock.clone();
                if cur_lock.as_ref().is_some_and(|l| !l.mine) {
                    if remaining <= 0.0 {
                        last_blocking = vec!["control_lock".into()];
                        break;
                    }
                    let lock_res = Box::pin(self.control_lock.wait(&WaitLockOptions {
                        session_key: opts.session_key.clone(),
                        auto_acquire: false,
                        timeout: Some(remaining),
                        interval: Some(interval_s.min(DEFAULT_WAIT_INTERVAL)),
                        ..Default::default()
                    }))
                    .await?;
                    lock_waited_s += lock_res.waited_s;
                    last_lock = lock_res.control_lock.clone();
                    if lock_res.timed_out {
                        last_blocking = vec!["control_lock".into()];
                        break;
                    }
                }
            }

            // Stage 2: device state & foreground app check (zero screenshots).
            checks += 1;
            let mut blocking: Vec<String> = Vec::new();
            let mut gone_match: Option<Value> = None;
            let mut fg_apps: Vec<Value> = Vec::new();
            let mut locked: Option<bool> = None;

            let paused = self.policy.is_paused().0;
            last_paused = paused;
            if opts.wait_unpaused && paused {
                blocking.push("paused".into());
            }
            if self.estop_status()?.active {
                blocking.push("estop_active".into());
            }

            if opts.wait_unlocked {
                match self.backend.status().await {
                    Ok(info) => {
                        locked = info.locked;
                        if locked == Some(true) {
                            blocking.push("device_locked".into());
                        }
                    }
                    Err(_) => {
                        locked = None;
                        blocking.push("device_status_unavailable".into());
                    }
                }
            }
            last_locked = locked;

            let need_ax_for_lock = opts.wait_unlocked
                && locked.is_none()
                && !blocking.iter().any(|r| r == "device_status_unavailable");
            if (need_foreground || need_ax_for_lock)
                && !blocking
                    .iter()
                    .any(|r| r == "device_locked" || r == "device_status_unavailable")
            {
                let (apps, ax_locked, fg_err) = self.inspect_foreground_apps().await;
                fg_apps = apps;
                last_fg_apps = fg_apps.clone();
                last_fg_err = fg_err.clone();
                if need_ax_for_lock {
                    if ax_locked == Some(true) {
                        locked = Some(true);
                        last_locked = Some(true);
                        blocking.push("device_locked".into());
                    } else if fg_err.is_some() && fg_apps.is_empty() {
                        blocking.push("lock_state_unknown".into());
                    }
                }
                if need_foreground && !blocking.iter().any(|r| r == "device_locked") {
                    if fg_err.is_some() && fg_apps.is_empty() {
                        blocking.push("foreground_app_unavailable".into());
                    } else {
                        for app in &fg_apps {
                            let app_name = app.get("name").and_then(Value::as_str);
                            let app_bid = app.get("bundle_id").and_then(Value::as_str);
                            if !bundle_filters.is_empty() && gone_match.is_none() {
                                if let Some(bid) = app_bid {
                                    let bid_low = bid.to_ascii_lowercase();
                                    for pat in &bundle_filters {
                                        if bid_low.starts_with(&pat.to_ascii_lowercase()) {
                                            let mut m =
                                                app.as_object().cloned().unwrap_or_default();
                                            m.insert(
                                                "matched_bundle_id".into(),
                                                Value::String(pat.clone()),
                                            );
                                            gone_match = Some(Value::Object(m));
                                            blocking.push("gone_bundle_id_still_foreground".into());
                                            break;
                                        }
                                    }
                                }
                            }
                            if !app_filters.is_empty() && gone_match.is_none() {
                                if let Some(name) = app_name {
                                    let name_low = name.to_lowercase();
                                    for pat in &app_filters {
                                        if name_low.contains(&pat.to_lowercase()) {
                                            let mut m =
                                                app.as_object().cloned().unwrap_or_default();
                                            m.insert(
                                                "matched_app".into(),
                                                Value::String(pat.clone()),
                                            );
                                            gone_match = Some(Value::Object(m));
                                            blocking.push("gone_app_still_foreground".into());
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            last_gone_match = gone_match;
            last_blocking = blocking.clone();

            // Stage 3: atomic acquire once all conditions pass.
            if blocking.is_empty() {
                if opts.auto_acquire {
                    if self.estop_status()?.active {
                        last_blocking = vec!["estop_active".into()];
                    } else {
                        let pre_acquire_snap = if self.trajectory.is_enabled() {
                            self.control_lock.active_lease_snapshot().ok().flatten()
                        } else {
                            None
                        };
                        match self.control_lock.change_with_process(
                            "acquire",
                            opts.session_key.as_deref(),
                            opts.owner.as_deref(),
                            opts.reason.as_deref(),
                            opts.ttl,
                            owner_process,
                        ) {
                            Ok(acq) => {
                                self.ensure_keep_awake_running().await;
                                if self.trajectory.is_enabled()
                                    && let Ok(Some(snap)) =
                                        self.control_lock.active_lease_snapshot()
                                {
                                    let ctx = current_call_context();
                                    self.trajectory.on_lock_acquired_with_prev(
                                        &snap,
                                        pre_acquire_snap.as_ref(),
                                        ctx.source,
                                    );
                                }
                                return Ok(serde_json::json!({
                                    "ok": true,
                                    "ready": true,
                                    "timed_out": false,
                                    "waited_s": round3(start.elapsed().as_secs_f64()),
                                    "lock_waited_s": round3(lock_waited_s),
                                    "checks": checks,
                                    "acquired": true,
                                    "control_lock": acq.control_lock,
                                    "keep_awake_active": true,
                                    "locked": locked,
                                    "paused": paused,
                                    "foreground_apps": fg_apps,
                                    "blocking_reasons": [],
                                }));
                            }
                            Err(err) if matches!(err.code(), "CONTROL_LOCKED" | "CONTROL_BUSY") => {
                                last_lock =
                                    self.control_lock.status(opts.session_key.as_deref())?;
                                last_blocking = vec!["control_lock".into()];
                            }
                            Err(err) => return Err(err),
                        }
                    }
                } else {
                    let cur_lock = self.control_lock.status(opts.session_key.as_deref())?;
                    last_lock = cur_lock.clone();
                    if opts.wait_lock && cur_lock.as_ref().is_some_and(|l| !l.mine) {
                        last_blocking = vec!["control_lock".into()];
                    } else {
                        return Ok(serde_json::json!({
                            "ok": true,
                            "ready": true,
                            "timed_out": false,
                            "waited_s": round3(start.elapsed().as_secs_f64()),
                            "lock_waited_s": round3(lock_waited_s),
                            "checks": checks,
                            "acquired": false,
                            "control_lock": cur_lock,
                            "locked": locked,
                            "paused": paused,
                            "foreground_apps": fg_apps,
                            "blocking_reasons": [],
                        }));
                    }
                }
            }

            let elapsed = start.elapsed().as_secs_f64();
            let remaining = timeout_s - elapsed;
            if remaining <= 0.0 {
                break;
            }
            if push_rx.is_none() {
                push_rx = self.backend.subscribe_push_events().await;
            }
            Self::sleep_or_push_wakeup(
                Duration::from_secs_f64(interval_s.min(remaining).max(0.005)),
                &mut push_rx,
            )
            .await;
        }

        let mut detail_parts: Vec<String> = Vec::new();
        for code in &last_blocking {
            if code == "control_lock" {
                if let Some(ref l) = last_lock {
                    detail_parts.push(format!("control_lock ({}: {})", l.owner, l.reason));
                    continue;
                }
            } else if matches!(
                code.as_str(),
                "gone_bundle_id_still_foreground" | "gone_app_still_foreground"
            ) {
                if let Some(ref m) = last_gone_match {
                    let name = m
                        .get("name")
                        .or_else(|| m.get("bundle_id"))
                        .and_then(Value::as_str)
                        .unwrap_or("unknown");
                    detail_parts.push(format!("{code}: {name}"));
                    continue;
                }
            }
            detail_parts.push(code.clone());
        }
        let detail_str = if detail_parts.is_empty() {
            "readiness condition not met".to_string()
        } else {
            detail_parts.join(", ")
        };

        let mut payload = serde_json::json!({
            "ok": false,
            "ready": false,
            "timed_out": true,
            "error": "WAIT_READY_TIMEOUT",
            "message": format!("Timed out after {timeout_s:.1}s waiting for device to become ready (blocked by: {detail_str})."),
            "waited_s": round3(start.elapsed().as_secs_f64()),
            "lock_waited_s": round3(lock_waited_s),
            "checks": checks,
            "acquired": false,
            "control_lock": last_lock,
            "locked": last_locked,
            "paused": last_paused,
            "foreground_apps": last_fg_apps,
            "blocking_reasons": last_blocking,
        });
        if let Some(obj) = payload.as_object_mut() {
            if let Some(m) = last_gone_match {
                obj.insert("matched_gone_app".into(), m);
            }
            if let Some(err) = last_fg_err {
                obj.insert("foreground_error".into(), Value::String(err));
            }
        }
        Ok(payload)
    }

    /// Start the non-intrusive 12s IndigoHID screen keep-awake background task.
    pub async fn start_keep_awake(&self) {
        self.ensure_keep_awake_running().await;
    }

    /// Put DisplayService and virtual HID to sleep immediately (restoring iOS software
    /// keyboard & Camera), optionally also stopping keep-awake.
    pub async fn daemon_sleep(&self, end_keep_awake: bool) -> CoreResult<Value> {
        self.sleep_hid_and_display_and_mark().await;
        if end_keep_awake {
            self.stop_keep_awake().await;
        }
        let keep_awake_active = self.state.lock().await.keep_awake_task.is_some();
        Ok(serde_json::json!({
            "ok": true,
            "slept": true,
            "keep_awake_active": keep_awake_active,
        }))
    }

    /// Force-connect to the device (even when no in-process session is open yet) and tear down
    /// any active or orphaned `DisplayService` media stream and virtual HID surface.
    pub async fn reset_display_stream(&self) -> CoreResult<()> {
        let gen_before = self.state.lock().await.hid_stream_activity_gen;
        self.clear_display_stream_marker(true);
        self.backend.reset_display_stream().await?;
        self.mark_hid_stream_slept(gen_before).await;
        Ok(())
    }

    /// Direct device fallback for `agent-iphone daemon sleep` when no background daemon is
    /// running: connects to the device, stops any active or orphaned `DisplayService` stream,
    /// and clears stale crash markers.
    pub async fn force_daemon_sleep(&self, end_keep_awake: bool) -> CoreResult<Value> {
        self.reset_display_stream().await?;
        if end_keep_awake {
            self.stop_keep_awake().await;
        }
        let keep_awake_active = self.state.lock().await.keep_awake_task.is_some();
        Ok(serde_json::json!({
            "ok": true,
            "slept": true,
            "direct": true,
            "keep_awake_active": keep_awake_active,
        }))
    }

    /// Best-effort bounded teardown invoked before an in-process CLI, REPL, ServeMirror, or MCP
    /// server process exits.
    ///
    /// Zero-cost (no tunnel/USB I/O) if this process never opened `DisplayService` / virtual HID,
    /// screen recording, or keep-awake.
    pub async fn teardown_on_process_exit(&self) {
        let (hid_active, recording_active, keep_awake_active) = {
            let st = self.state.lock().await;
            (
                st.hid_stream_activity_gen > st.last_slept_hid_stream_gen,
                st.recording_active,
                st.keep_awake_task.is_some(),
            )
        };
        if recording_active {
            let gen_before = self.state.lock().await.hid_stream_activity_gen;
            let _ = tokio::time::timeout(Duration::from_secs(3), self.backend.record_stop()).await;
            {
                let mut st = self.state.lock().await;
                st.recording_active = false;
                st.recording_path = None;
            }
            self.mark_hid_stream_slept(gen_before).await;
        }
        if hid_active || recording_active {
            let _ = tokio::time::timeout(
                Duration::from_secs(3),
                self.sleep_hid_and_display_and_mark(),
            )
            .await;
        }
        if keep_awake_active {
            self.stop_keep_awake().await;
        }
        if !self.backend.is_mock() {
            self.clear_display_stream_marker(false);
        }
    }

    /// Lightweight daemon health payload for `agent-iphone daemon status`.
    pub async fn daemon_health(&self) -> Value {
        let st = self.state.lock().await;
        let keep_awake_active = st.keep_awake_task.is_some();
        let recording_active = st.recording_active;
        let idle_seconds = st
            .last_activity_at
            .map(|t| t.elapsed().as_secs_f64())
            .unwrap_or(0.0);
        drop(st);
        let (paused, pause_reason) = self.policy.is_paused();
        let trajectory_capture = self.trajectory.status();
        serde_json::json!({
            "ok": true,
            "running": true,
            "implementation": "rust",
            "version": env!("CARGO_PKG_VERSION"),
            "control_enabled": self.policy.allow_control,
            "keep_awake_active": keep_awake_active,
            "recording_active": recording_active,
            "idle_seconds": (idle_seconds * 10.0).round() / 10.0,
            "paused": paused,
            "pause_reason": pause_reason,
            "pid": std::process::id(),
            "trajectory_capture": trajectory_capture,
        })
    }

    /// Spawn the daemon idle watchdog matching `AGENT_IPHONE_IDLE_STREAM_TIMEOUT` (default 45s)
    /// and `AGENT_IPHONE_IDLE_KEEP_AWAKE_TIMEOUT` (default 0s = never stop keep-awake).
    pub fn spawn_idle_watchdog(
        self: &Arc<Self>,
        idle_stream_timeout_s: f64,
        idle_keep_awake_timeout_s: f64,
    ) -> tokio::task::JoinHandle<()> {
        self.spawn_idle_watchdog_with_interval(
            idle_stream_timeout_s,
            idle_keep_awake_timeout_s,
            Duration::from_secs(5),
        )
    }

    pub(crate) fn build_idle_lifecycle_config(
        idle_stream_timeout_s: f64,
        idle_keep_awake_timeout_s: f64,
    ) -> IdleLifecycleConfig {
        IdleLifecycleConfig {
            idle_stream_timeout_ms: if idle_stream_timeout_s.is_finite()
                && idle_stream_timeout_s > 0.0
            {
                (idle_stream_timeout_s * 1000.0).round() as u64
            } else {
                0
            },
            idle_keep_awake_timeout_ms: if idle_keep_awake_timeout_s.is_finite()
                && idle_keep_awake_timeout_s > 0.0
            {
                (idle_keep_awake_timeout_s * 1000.0).round() as u64
            } else {
                0
            },
        }
    }

    fn spawn_idle_watchdog_with_interval(
        self: &Arc<Self>,
        idle_stream_timeout_s: f64,
        idle_keep_awake_timeout_s: f64,
        poll_interval: Duration,
    ) -> tokio::task::JoinHandle<()> {
        let client = Arc::clone(self);
        let cfg =
            Self::build_idle_lifecycle_config(idle_stream_timeout_s, idle_keep_awake_timeout_s);
        let poll_interval = poll_interval.max(Duration::from_millis(10));
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(poll_interval).await;
                let _ = client.run_idle_watchdog_tick(cfg).await;
            }
        })
    }

    /// Execute one idle-watchdog evaluation tick.
    ///
    /// Uses a monotonic `hid_stream_activity_gen` counter (compared against
    /// `last_slept_hid_stream_gen`) instead of a wall-clock tick window so every new HID/display
    /// stream activity reliably triggers `sleep_hid_and_display()` after the idle timeout
    /// regardless of timer jitter or concurrent activity. Read-only RPCs update only
    /// `last_activity_at` and never reset `last_hid_stream_activity_at`.
    pub(crate) async fn run_idle_watchdog_tick(&self, cfg: IdleLifecycleConfig) -> IdleAction {
        self.heal_orphaned_display_stream_if_needed().await;
        if self.trajectory.is_enabled() {
            let snap = self.control_lock.active_lease_snapshot().ok().flatten();
            let halted = self.trajectory_halted_reason();
            self.trajectory.check_lease_expiry(snap.as_ref(), halted);
        }
        let (
            general_elapsed_ms,
            hid_elapsed_ms,
            hid_activity_gen,
            last_slept_gen,
            recording,
            keep_awake,
        ) = {
            let st = self.state.lock().await;
            let general_elapsed_ms = st.last_activity_at.map(|t| t.elapsed().as_millis() as u64);
            let hid_elapsed_ms = st
                .last_hid_stream_activity_at
                .map(|t| t.elapsed().as_millis() as u64);
            (
                general_elapsed_ms,
                hid_elapsed_ms,
                st.hid_stream_activity_gen,
                st.last_slept_hid_stream_gen,
                st.recording_active,
                st.keep_awake_task.is_some(),
            )
        };

        let now = now_epoch_ms();
        let hid_display_active =
            hid_activity_gen > last_slept_gen && !recording && hid_elapsed_ms.is_some();

        let sleep_hid_display = if hid_display_active {
            let hid_idle_ms = hid_elapsed_ms.unwrap_or(0);
            cfg.evaluate_idle(
                DeviceLifecycleState {
                    hid_display_active: true,
                    keep_awake_active: false,
                    last_activity_ms: now.saturating_sub(hid_idle_ms),
                },
                now,
            )
            .sleep_hid_display
        } else {
            false
        };

        let stop_keep_awake = if keep_awake && general_elapsed_ms.is_some() {
            let general_idle_ms = general_elapsed_ms.unwrap_or(0);
            cfg.evaluate_idle(
                DeviceLifecycleState {
                    hid_display_active: false,
                    keep_awake_active: true,
                    last_activity_ms: now.saturating_sub(general_idle_ms),
                },
                now,
            )
            .stop_keep_awake
        } else {
            false
        };

        if sleep_hid_display {
            let _ = self.backend.sleep_hid_and_display().await;
            self.mark_hid_stream_slept(hid_activity_gen).await;
        }
        if stop_keep_awake {
            self.stop_keep_awake().await;
        }

        IdleAction {
            sleep_hid_display,
            stop_keep_awake,
        }
    }

    async fn touch_activity(&self) {
        self.state.lock().await.last_activity_at = Some(Instant::now());
    }

    async fn touch_hid_stream_activity(&self) {
        let now = Instant::now();
        let was_inactive = {
            let mut st = self.state.lock().await;
            let inactive =
                st.hid_stream_activity_gen <= st.last_slept_hid_stream_gen && !st.recording_active;
            st.last_activity_at = Some(now);
            st.last_hid_stream_activity_at = Some(now);
            st.hid_stream_activity_gen = st.hid_stream_activity_gen.saturating_add(1);
            inactive
        };
        if was_inactive && !self.backend.is_mock() && !self.policy.dry_run {
            self.write_display_stream_marker();
        }
    }

    async fn mark_hid_stream_slept(&self, slept_gen: u64) {
        let now_inactive = {
            let mut st = self.state.lock().await;
            if slept_gen > st.last_slept_hid_stream_gen {
                st.last_slept_hid_stream_gen = slept_gen;
            }
            st.last_slept_hid_stream_gen >= st.hid_stream_activity_gen && !st.recording_active
        };
        if now_inactive && !self.backend.is_mock() {
            self.clear_display_stream_marker(false);
        }
    }

    async fn sleep_hid_and_display_and_mark(&self) {
        let gen_before = self.state.lock().await.hid_stream_activity_gen;
        let _ = self.backend.sleep_hid_and_display().await;
        self.mark_hid_stream_slept(gen_before).await;
        self.heal_orphaned_display_stream_if_needed().await;
    }

    fn display_stream_marker_path(&self) -> PathBuf {
        self.runtime_dir.join(ACTIVE_DISPLAY_STREAM_FILENAME)
    }

    fn write_display_stream_marker(&self) {
        let marker = ActiveDisplayStreamMarker {
            pid: std::process::id(),
            started_at_ms: now_epoch_ms(),
        };
        let path = self.display_stream_marker_path();
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(bytes) = serde_json::to_vec(&marker) {
            let _ = write_0600_bytes(&path, &bytes);
        }
    }

    fn clear_display_stream_marker(&self, unconditional: bool) {
        let path = self.display_stream_marker_path();
        if !path.exists() {
            return;
        }
        if !unconditional
            && let Ok(raw) = std::fs::read_to_string(&path)
            && let Ok(marker) = serde_json::from_str::<ActiveDisplayStreamMarker>(&raw)
            && marker.pid != std::process::id()
            && is_stream_owner_pid_alive(marker.pid, marker.started_at_ms, now_epoch_ms())
        {
            return;
        }
        let _ = std::fs::remove_file(&path);
    }

    /// Detect if a prior `agent-iphone` / `agent-iphone-mcp` process died (`SIGKILL` / panic)
    /// while holding an active `DisplayService` stream on this device runtime dir, and
    /// automatically call `reset_display_stream()` so iOS Camera/Face ID/keyboard recover.
    pub async fn heal_orphaned_display_stream_if_needed(&self) -> bool {
        if self.backend.is_mock() || self.policy.dry_run {
            return false;
        }
        let path = self.display_stream_marker_path();
        let Ok(raw) = std::fs::read_to_string(&path) else {
            return false;
        };
        let now = now_epoch_ms();
        let dead_pid = match serde_json::from_str::<ActiveDisplayStreamMarker>(&raw) {
            Ok(marker) => {
                if marker.pid == std::process::id()
                    || is_stream_owner_pid_alive(marker.pid, marker.started_at_ms, now)
                {
                    return false;
                }
                Some(marker.pid)
            }
            Err(_) => {
                let _ = std::fs::remove_file(&path);
                return false;
            }
        };
        // Remove marker before resetting so we never loop if no device is currently connected.
        let _ = std::fs::remove_file(&path);
        if let Some(pid) = dead_pid {
            tracing::warn!(
                dead_pid = pid,
                "Detected orphaned DisplayService stream marker from terminated process; resetting DisplayService to restore Camera/HID"
            );
            let _ =
                tokio::time::timeout(Duration::from_secs(6), self.backend.reset_display_stream())
                    .await;
            return true;
        }
        false
    }

    async fn ensure_keep_awake_running(&self) {
        let mut st = self.state.lock().await;
        if st.keep_awake_task.is_some() {
            return;
        }
        let backend = Arc::clone(&self.backend);
        let handle = tokio::spawn(async move {
            loop {
                if let Err(err) = backend.keep_awake_pulse().await {
                    debug!("keep-awake pulse skipped: {err}");
                }
                tokio::time::sleep(Duration::from_secs(12)).await;
            }
        });
        st.keep_awake_task = Some(handle);
    }

    async fn stop_keep_awake(&self) {
        let mut st = self.state.lock().await;
        if let Some(h) = st.keep_awake_task.take() {
            h.abort();
        }
    }

    /// Pause AI mutations and immediately release virtual HID so the human can type.
    ///
    /// Triggered explicitly by the human operator (`agent-iphone stop` / `agent-iphone pause`
    /// or web-mirror takeover). Agents over MCP/RPC use [`Self::release_hid_for_human`] instead
    /// so they cannot latch a persistent manual lock.
    pub async fn pause(&self, reason: Option<String>) -> CoreResult<Value> {
        self.policy.set_paused(true, reason.clone());
        self.takeover_guard.on_takeover();
        self.trajectory.on_lock_ended("paused", "halted");
        self.sleep_hid_and_display_and_mark().await;
        Ok(serde_json::json!({
            "ok": true,
            "paused": true,
            "reason": reason,
            "message": "AI control stopped and virtual HID released. Run `agent-iphone resume` (or `agent-iphone stop --clear`) to resume.",
        }))
    }

    /// Release virtual HID and DisplayService so the human can type on the iPhone
    /// without latching a persistent `PAUSED_BY_HUMAN` manual lock.
    pub async fn release_hid_for_human(&self, reason: Option<String>) -> CoreResult<Value> {
        self.sleep_hid_and_display_and_mark().await;
        Ok(serde_json::json!({
            "ok": true,
            "paused": false,
            "hid_released": true,
            "reason": reason,
            "message": "Virtual HID released; human can safely type on the iPhone. Run `agent-iphone stop` to halt AI control.",
        }))
    }

    /// Resume AI control mutations after human takeover (enforces local operator anti-self-approval).
    pub async fn resume(&self) -> CoreResult<Value> {
        self.resume_local_operator().await
    }

    pub async fn apps(
        &self,
        query: Option<&str>,
        include_hidden: bool,
        include_internal: bool,
    ) -> CoreResult<Vec<AppInfoEntry>> {
        self.backend
            .list_apps(include_hidden, include_internal, query)
            .await
    }

    pub async fn icons(&self) -> CoreResult<Vec<IconEntry>> {
        self.backend.icons().await
    }

    /// Read full accessibility tree via `remoteAXService`.
    pub async fn read(
        &self,
        app_only: bool,
        include_offscreen: bool,
        full: bool,
        raw: bool,
        max_age_ms: Option<u64>,
    ) -> CoreResult<Value> {
        self.read_with_fallback(app_only, include_offscreen, full, raw, max_age_ms, None)
            .await
    }

    /// Read full accessibility tree via `remoteAXService`, optionally falling back to Vision/OCR
    /// (`fallback = Some("vision" | "auto")`) when `remoteAXService` is unresponsive or in cooldown
    /// (e.g. Metal/PencilKit apps like Apple Freeform).
    pub async fn read_with_fallback(
        &self,
        app_only: bool,
        include_offscreen: bool,
        full: bool,
        raw: bool,
        max_age_ms: Option<u64>,
        fallback: Option<&str>,
    ) -> CoreResult<Value> {
        self.heal_orphaned_display_stream_if_needed().await;
        let max_age = max_age_ms.map(Duration::from_millis);
        let allow_vision_fallback = matches!(
            fallback.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
            Some("vision" | "auto" | "ocr")
        );
        let read_res = self
            .read_ax_normalized(max_age, full, include_offscreen, raw)
            .await;
        let (seq, mut screen) = match read_res {
            Ok(pair) => pair,
            Err(err) if is_ax_unavailable_error(&err) && allow_vision_fallback => {
                let elements_mode = if fallback.is_some_and(|s| s.eq_ignore_ascii_case("ocr")) {
                    "ocr"
                } else {
                    "vision"
                };
                let obs = Box::pin(self.observe(&ObserveOptions {
                    elements_mode: Some(elements_mode.to_string()),
                    include_image: false,
                    skip_icon_detector: elements_mode == "ocr",
                    ..ObserveOptions::default()
                }))
                .await?;
                let mut vision_screen = vision_elements_to_ax_screen(&obs.elements, &obs.geometry);
                scrub_otp_in_ax_elements(&mut vision_screen.elements);
                return Ok(serde_json::json!({
                    "ok": true,
                    "source": "vision_fallback",
                    "elements_engine": obs.elements_engine,
                    "seq": 0,
                    "width": vision_screen.width,
                    "height": vision_screen.height,
                    "apps": vision_screen.apps,
                    "elements": vision_screen.elements,
                    "element_count": vision_screen.element_count,
                }));
            }
            Err(err) => {
                return Err(if is_ax_unavailable_error(&err) {
                    ax_unavailable_hint_error("read", &err)
                } else {
                    err
                });
            }
        };
        let active_alert = detect_active_alert(&screen);
        if app_only {
            if let Some(front_pid) = screen.apps.first().map(|a| a.pid) {
                screen
                    .elements
                    .retain(|e| e.app_pid.unwrap_or(e.pid) == front_pid);
                screen.element_count = screen.elements.len();
            }
        }
        scrub_otp_in_ax_elements(&mut screen.elements);
        let mut out = serde_json::json!({
            "ok": true,
            "source": "ax",
            "seq": seq,
            "width": screen.width,
            "height": screen.height,
            "apps": screen.apps,
            "elements": screen.elements,
            "element_count": screen.element_count,
        });
        if let Some(alert) = active_alert
            && let Some(obj) = out.as_object_mut()
        {
            obj.insert("active_alert".into(), serde_json::to_value(alert)?);
        }
        if self.trajectory.is_enabled() {
            let lease_snap = self.control_lock.active_lease_snapshot().ok().flatten();
            let halted = self.trajectory_halted_reason();
            self.trajectory.sync_with_lease(lease_snap.as_ref(), halted);
            self.trajectory
                .stage_json_artifact("ax_tree", "read_ax", &out);
        }
        Ok(out)
    }

    /// Find accessibility-tree elements matching a selector string or object.
    ///
    /// Automatically falls back to Vision/OCR (`observe --elements-mode vision`) when
    /// `remoteAXService` is unresponsive or in cooldown on the attached device/OS build.
    pub async fn find(
        &self,
        selector_val: &Value,
        include_offscreen: bool,
        limit: Option<usize>,
    ) -> CoreResult<Value> {
        let sel = parse_selector_value(selector_val)?;
        let need_full = sel.needs_identifier();
        match self
            .read_ax_normalized(
                Some(Duration::from_millis(1500)),
                need_full,
                include_offscreen,
                false,
            )
            .await
        {
            Ok((_, mut screen)) => {
                scrub_otp_in_ax_elements(&mut screen.elements);
                let mut matches = sel.find_in_screen(&screen);
                if let Some(lim) = limit {
                    matches.truncate(lim);
                }
                let resp = serde_json::json!({
                    "ok": true,
                    "source": "ax",
                    "selector": sel.describe(),
                    "count": matches.len(),
                    "elements": matches,
                });
                if self.trajectory.is_enabled() {
                    let lease_snap = self.control_lock.active_lease_snapshot().ok().flatten();
                    let halted = self.trajectory_halted_reason();
                    self.trajectory.sync_with_lease(lease_snap.as_ref(), halted);
                    self.trajectory
                        .stage_json_artifact("ax_tree", "find_ax", &resp);
                }
                Ok(resp)
            }
            Err(err) if is_ax_unavailable_error(&err) => {
                let fallback_mode = if sel.role.is_none() { "ocr" } else { "vision" };
                let obs = Box::pin(self.observe(&ObserveOptions {
                    elements_mode: Some(fallback_mode.to_string()),
                    include_image: false,
                    skip_icon_detector: sel.role.is_none(),
                    ..ObserveOptions::default()
                }))
                .await?;
                let vision_screen = vision_elements_to_ax_screen(&obs.elements, &obs.geometry);
                let mut matches = sel.find_in_screen(&vision_screen);
                if let Some(lim) = limit {
                    matches.truncate(lim);
                }
                let elements: Vec<Value> = matches
                    .iter()
                    .map(|el| {
                        serde_json::json!({
                            "ref": el.id,
                            "id": el.id,
                            "role": el.role,
                            "label": el.label,
                            "value": el.value,
                            "identifier": el.identifier,
                            "frame": el.frame,
                            "source": "vision_fallback",
                        })
                    })
                    .collect();
                Ok(serde_json::json!({
                    "ok": true,
                    "source": "vision_fallback",
                    "selector": sel.describe(),
                    "count": elements.len(),
                    "elements": elements,
                }))
            }
            Err(err) => Err(err),
        }
    }

    /// Walk focused accessibility elements (compat alias for `phone_ax`).
    pub async fn ax_walk(&self, max_elements: Option<usize>) -> CoreResult<Value> {
        let (_, mut screen) = self
            .read_ax_normalized(Some(Duration::from_millis(1500)), true, false, false)
            .await
            .map_err(|err| {
                if is_ax_unavailable_error(&err) {
                    ax_unavailable_hint_error("ax", &err)
                } else {
                    err
                }
            })?;
        scrub_otp_in_ax_elements(&mut screen.elements);
        let limit = max_elements.unwrap_or(200);
        let items: Vec<Value> = screen
            .elements
            .iter()
            .take(limit)
            .map(|e| {
                serde_json::json!({
                    "id": e.id,
                    "role": e.role,
                    "label": e.label,
                    "value": e.value,
                    "identifier": e.identifier,
                    "frame": e.frame,
                })
            })
            .collect();
        let resp = serde_json::json!({
            "ok": true,
            "count": items.len(),
            "elements": items,
        });
        if self.trajectory.is_enabled() {
            let lease_snap = self.control_lock.active_lease_snapshot().ok().flatten();
            let halted = self.trajectory_halted_reason();
            self.trajectory.sync_with_lease(lease_snap.as_ref(), halted);
            self.trajectory
                .stage_json_artifact("ax_tree", "ax_walk", &resp);
        }
        Ok(resp)
    }

    async fn capture_fast_screenshot(&self, prefer_jpeg: bool) -> CoreResult<Vec<u8>> {
        if prefer_jpeg {
            match self.backend.screenshot(true).await {
                Ok(bytes) if !bytes.is_empty() => return Ok(bytes),
                Ok(_) => {}
                Err(err) if err.code() == "UNSUPPORTED" => {}
                Err(err) => return Err(err),
            }
        }
        self.backend.screenshot(false).await
    }

    /// Capture the latest upright screenshot directly from an active live HEVC display/recording
    /// stream (`subscribe_hevc_stream()`) via host `ffmpeg`, avoiding multi-megabyte Wi-Fi PNG
    /// transfers (~100–250 ms vs 2.5–5.0 s on bright iPad screens).
    ///
    /// `subscribe_hevc_stream()` automatically triggers an on-demand RTCP `PLI+FIR` keyframe
    /// request so this captures a brand-new post-action IDR frame rather than a stale cached
    /// keyframe (falling back to the cached IDR only if the screen is completely static).
    /// Returns `None` if no live HEVC stream is active or `ffmpeg` is unavailable so callers
    /// cleanly fall back to ScreenCapture.
    async fn capture_live_stream_screenshot(&self, prefer_jpeg: bool) -> Option<Vec<u8>> {
        let (cached_kf, mut rx) = self.subscribe_hevc_stream().await.ok().flatten()?;
        let cached_seq = cached_kf.as_ref().map(|kf| kf.seq).unwrap_or(0);
        let mut annex_b = Vec::with_capacity(64 * 1024);
        let mut last_seq = 0u64;

        // Wait briefly for the on-demand PLI+FIR fresh IDR keyframe so recent UI/drawing mutations
        // are guaranteed to appear instead of decoding an older cached IDR.
        let fresh_wait = if cached_kf.is_some() {
            Duration::from_millis(450)
        } else {
            Duration::from_millis(750)
        };
        let deadline = Instant::now() + fresh_wait;
        while Instant::now() < deadline {
            let rem = deadline.saturating_duration_since(Instant::now());
            match tokio::time::timeout(rem.min(Duration::from_millis(50)), rx.recv()).await {
                Ok(Ok(f)) if f.is_keyframe && f.seq > cached_seq => {
                    last_seq = f.seq;
                    annex_b.extend_from_slice(&f.annex_b);
                    break;
                }
                Ok(Ok(_)) => continue,
                Ok(Err(tokio::sync::broadcast::error::RecvError::Lagged(_))) => continue,
                Ok(Err(tokio::sync::broadcast::error::RecvError::Closed)) => break,
                Err(_) => continue,
            }
        }

        if annex_b.is_empty() {
            let kf = cached_kf?;
            annex_b.extend_from_slice(&kf.annex_b);
        } else {
            // Drain any immediately-queued contiguous delta frames (or a newer IDR) following our
            // fresh keyframe without skipping across sequence gaps.
            let mut extra_frames = 0usize;
            while extra_frames < 60 {
                match rx.try_recv() {
                    Ok(f) => {
                        if f.is_keyframe {
                            annex_b.clear();
                            last_seq = f.seq;
                            annex_b.extend_from_slice(&f.annex_b);
                            extra_frames += 1;
                        } else if f.seq == last_seq.saturating_add(1) {
                            last_seq = f.seq;
                            annex_b.extend_from_slice(&f.annex_b);
                            extra_frames += 1;
                        } else {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
        }
        let orient = {
            let guard = self.state.lock().await;
            guard
                .last_geometry
                .as_ref()
                .map(|g| g.orientation.clone())
                .unwrap_or_else(|| "portrait".to_string())
        };
        let vf = match Self::recording_rotation_for_orientation(&orient) {
            270 => Some("transpose=2"),
            90 => Some("transpose=1"),
            180 => Some("hflip,vflip"),
            _ => None,
        };
        let ext = if prefer_jpeg { "jpg" } else { "png" };
        let tmp_dir = tempfile::tempdir().ok()?;
        let out_path = tmp_dir.path().join(format!("stream_frame.{ext}"));
        let mut cmd = tokio::process::Command::new("ffmpeg");
        cmd.args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "hevc",
            "-i",
            "pipe:0",
        ]);
        if let Some(filter) = vf {
            cmd.args(["-vf", filter]);
        }
        if prefer_jpeg {
            cmd.args(["-q:v", "3"]);
        }
        cmd.args(["-update", "1"]);
        cmd.arg(&out_path);
        cmd.stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        let mut child = cmd.spawn().ok()?;
        if let Some(mut stdin) = child.stdin.take() {
            use tokio::io::AsyncWriteExt;
            let _ = stdin.write_all(&annex_b).await;
            let _ = stdin.shutdown().await;
        }
        let status = tokio::time::timeout(Duration::from_secs(4), child.wait())
            .await
            .ok()?
            .ok()?;
        if !status.success() {
            return None;
        }
        let bytes = std::fs::read(&out_path).ok()?;
        if bytes.is_empty() { None } else { Some(bytes) }
    }

    /// Inspect live HEVC [`agent_iphone_protocol::StreamHealth`] (including zero-decode `MotionMeter`)
    /// when a CoreDevice `DisplayService` stream is active.
    pub async fn live_stream_health(
        &self,
    ) -> CoreResult<Option<agent_iphone_protocol::StreamHealth>> {
        self.backend.live_stream_health().await
    }

    /// Subscribe to live depacketized HEVC frames (`(cached_latest_keyframe, receiver)`) when
    /// supported by the active backend.
    pub async fn subscribe_hevc_stream(
        &self,
    ) -> CoreResult<
        Option<(
            Option<agent_iphone_protocol::LiveHevcFrame>,
            tokio::sync::broadcast::Receiver<agent_iphone_protocol::LiveHevcFrame>,
        )>,
    > {
        self.touch_hid_stream_activity().await;
        let res = self.backend.subscribe_hevc_stream().await?;
        if res.is_some() {
            self.touch_hid_stream_activity().await;
        }
        Ok(res)
    }

    /// Capture live CoreDevice `DisplayService` system audio (`audio_udp`) for `duration_secs`
    /// (`0.1..=60.0`, default `5.0`) into a `0600` PCM16 WAV file confined inside `<runtime_dir>/audio/`.
    pub async fn capture_system_audio(
        &self,
        duration_secs: Option<f64>,
        output_path: Option<&str>,
    ) -> CoreResult<Value> {
        let dur = duration_secs
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(5.0)
            .clamp(0.1, 60.0);

        let audio_dir = self.runtime_dir.join("audio");
        std::fs::create_dir_all(&audio_dir)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&audio_dir, std::fs::Permissions::from_mode(0o700));
        }
        let wav_path = match output_path.map(str::trim).filter(|s| !s.is_empty()) {
            Some(raw) => {
                let p = Path::new(raw);
                let candidate = if p.is_absolute() {
                    p.to_path_buf()
                } else {
                    audio_dir.join(p)
                };
                self.confine_host_path_in_runtime_dir(&candidate, false)?
            }
            None => {
                let default_path = audio_dir.join(format!("capture-{}.wav", uuid::Uuid::new_v4()));
                self.confine_host_path_in_runtime_dir(&default_path, false)?
            }
        };
        if let Some(parent) = wav_path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        self.touch_hid_stream_activity().await;
        let mut rx = self
            .backend
            .subscribe_audio_stream()
            .await?
            .ok_or_else(|| {
                CoreError::coded(
                    "AUDIO_CAPTURE_UNSUPPORTED",
                    "Live CoreDevice system audio capture requires a userspace USB or Wi-Fi CoreDevice session.",
                )
            })?;
        self.touch_hid_stream_activity().await;

        let deadline = tokio::time::Instant::now() + Duration::from_secs_f64(dur);
        let mut packets: Vec<agent_iphone_protocol::LiveAudioPacket> = Vec::new();
        while tokio::time::Instant::now() < deadline {
            let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
            if rem.is_zero() {
                break;
            }
            match tokio::time::timeout(rem, rx.recv()).await {
                Ok(Ok(pkt)) => packets.push(pkt),
                Ok(Err(tokio::sync::broadcast::error::RecvError::Lagged(_))) => continue,
                Ok(Err(tokio::sync::broadcast::error::RecvError::Closed)) | Err(_) => break,
            }
        }
        self.touch_hid_stream_activity().await;

        let total_payload_bytes: usize = packets.iter().map(|p| p.payload.len()).sum();
        let observed_pt = packets.first().map(|p| p.payload_type);

        if packets.is_empty() || total_payload_bytes == 0 {
            let sample_count = (dur * 16_000.0).round().max(160.0) as usize;
            let wav_bytes = encode_pcm16_wav_bytes(16_000, 1, &vec![0i16; sample_count]);
            write_0600_bytes(&wav_path, &wav_bytes)?;
            return Ok(serde_json::json!({
                "ok": true,
                "wav_path": wav_path.display().to_string(),
                "duration_secs": dur,
                "packets_captured": packets.len(),
                "zero_packets": true,
                "payload_bytes": 0,
                "sample_rate": 16000,
                "channels": 1,
                "decode_method": "digital_silence_zero_packets",
            }));
        }

        // Persist raw concatenated payload bytes inside `<runtime_dir>/audio/` with 0600 mode.
        let mut raw_payload = Vec::with_capacity(total_payload_bytes);
        for pkt in &packets {
            raw_payload.extend_from_slice(&pkt.payload);
        }
        let raw_path = wav_path.with_extension("rtp.raw");
        write_0600_bytes(&raw_path, &raw_payload)?;

        match observed_pt {
            // Static RFC 3551 L16 big-endian 16-bit PCM (PT 10 = stereo 44.1kHz, PT 11 = mono 44.1kHz).
            // Dynamic RTP payload types (96..=127, e.g. CoreDevice AVConference AAC-ELD / Opus) are
            // never guessed as raw PCM and are routed through `ffmpeg` below.
            Some(pt @ (10 | 11)) => {
                let channels: u16 = if pt == 10 { 2 } else { 1 };
                let mut samples = Vec::with_capacity(raw_payload.len() / 2);
                for pair in raw_payload.as_chunks::<2>().0 {
                    samples.push(i16::from_be_bytes(*pair));
                }
                let wav_bytes = encode_pcm16_wav_bytes(44_100, channels, &samples);
                write_0600_bytes(&wav_path, &wav_bytes)?;
                Ok(serde_json::json!({
                    "ok": true,
                    "wav_path": wav_path.display().to_string(),
                    "raw_payload_path": raw_path.display().to_string(),
                    "duration_secs": dur,
                    "packets_captured": packets.len(),
                    "zero_packets": false,
                    "payload_bytes": total_payload_bytes,
                    "payload_type": pt,
                    "sample_rate": 44100,
                    "channels": channels,
                    "decode_method": "native_rtp_l16",
                }))
            }
            other_pt => {
                if let Ok(report) =
                    transcode_dynamic_rtp_to_wav_0600(&packets, &audio_dir, &wav_path).await
                {
                    return Ok(serde_json::json!({
                        "ok": true,
                        "wav_path": wav_path.display().to_string(),
                        "raw_payload_path": raw_path.display().to_string(),
                        "duration_secs": dur,
                        "packets_captured": packets.len(),
                        "zero_packets": false,
                        "payload_bytes": total_payload_bytes,
                        "payload_type": other_pt,
                        "codec": report.codec,
                        "sample_rate": report.sample_rate,
                        "channels": report.channels,
                        "decode_method": report.decoder,
                    }));
                }
                let _ = std::fs::remove_file(&wav_path);
                Err(CoreError::with_details(
                    "AUDIO_TRANSCODE_UNAVAILABLE",
                    format!(
                        "Captured {} CoreDevice system audio RTP packet(s) ({total_payload_bytes} bytes, PT={other_pt:?}), \
                         but neither pure-Rust static RTP codec, macOS `afconvert`, nor `ffmpeg` could transcode payload into PCM16 WAV.",
                        packets.len()
                    ),
                    Some(
                        "On macOS `/usr/bin/afconvert` handles ADTS-AAC natively; on Linux/Windows install `ffmpeg` on PATH for dynamic AAC/Opus payloads, or inspect `raw_payload_path`."
                            .into(),
                    ),
                    serde_json::json!({
                        "packets_captured": packets.len(),
                        "payload_bytes": total_payload_bytes,
                        "payload_type": other_pt,
                        "raw_payload_path": raw_path.display().to_string(),
                    }),
                ))
            }
        }
    }

    /// Capture an in-memory downscaled JPEG frame without writing any files to disk
    /// (used by `serve-mirror` fallback so `<runtime_dir>/screenshots/` is never polluted).
    pub async fn fast_screenshot_jpeg(&self, max_dim: u32, quality: u8) -> CoreResult<Vec<u8>> {
        let raw = self.capture_fast_screenshot(true).await?;
        let q = quality.clamp(10, 100);
        let max_d = max_dim.max(64);
        tokio::task::spawn_blocking(move || -> CoreResult<Vec<u8>> {
            let img = image::load_from_memory(&raw).map_err(|e| CoreError::Vision(e.into()))?;
            let (w, h) = (img.width(), img.height());
            let resized = if w.max(h) > max_d {
                img.resize(max_d, max_d, image::imageops::FilterType::Triangle)
            } else {
                img
            };
            let rgb = resized.to_rgb8();
            let mut out = Vec::with_capacity(64 * 1024);
            let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, q);
            enc.encode_image(&rgb)
                .map_err(|e| CoreError::Vision(e.into()))?;
            Ok(out)
        })
        .await
        .map_err(|e| CoreError::coded("INTERNAL", format!("JPEG encode task panicked: {e}")))?
    }

    /// Capture screenshot + OCR/Apple Vision/ONNX elements + Cobalt SoM + coordinate grid.
    pub async fn observe(&self, opts: &ObserveOptions) -> CoreResult<PhoneObservation> {
        if self.trajectory.is_enabled() && !current_call_context().in_outer_step {
            let lease_snap = self.control_lock.active_lease_snapshot().ok().flatten();
            let halted = self.trajectory_halted_reason();
            self.trajectory
                .check_lease_expiry(lease_snap.as_ref(), halted);
            let tok = if halted.is_none() {
                self.trajectory
                    .begin_step("direct", None, lease_snap.as_ref())
            } else {
                None
            };
            let ctx = TrajectoryCallContext {
                in_outer_step: true,
                source: "direct",
                parent_seq: self.trajectory.current_next_seq(),
                step_id: tok.as_ref().map(|t| t.step_id()),
                suppress_unchanged_screenshots: false,
            };
            let res = TRAJECTORY_CALL_CONTEXT
                .scope(ctx, Box::pin(self.observe_inner(opts)))
                .await;
            if let Some(tok) = tok {
                let req_val = serde_json::to_value(opts).unwrap_or(Value::Null);
                match &res {
                    Ok(obs) => {
                        let resp_val = serde_json::to_value(obs).ok();
                        self.trajectory.finish_step(
                            Some(tok),
                            StepRecordInput {
                                method: "observe".to_string(),
                                peer_pid: None,
                                peer_uid: None,
                                mcp_meta: None,
                                request: req_val,
                                ok: true,
                                error_code: None,
                                error_message: None,
                                response: resp_val,
                            },
                        );
                    }
                    Err(err) => {
                        self.trajectory.finish_step(
                            Some(tok),
                            StepRecordInput {
                                method: "observe".to_string(),
                                peer_pid: None,
                                peer_uid: None,
                                mcp_meta: None,
                                request: req_val,
                                ok: false,
                                error_code: Some(err.code().to_string()),
                                error_message: Some(err.to_string()),
                                response: None,
                            },
                        );
                    }
                }
            }
            return res;
        }
        Box::pin(self.observe_inner(opts)).await
    }

    async fn observe_inner(&self, opts: &ObserveOptions) -> CoreResult<PhoneObservation> {
        self.check_admitted_async(opts.session_key.as_deref())
            .await?;
        self.heal_orphaned_display_stream_if_needed().await;

        // Request on-device hardware JPEG (~150-250 KB vs ~5.1 MB PNG over Wi-Fi jktcp) unless
        // the caller explicitly requested lossless PNG inline output or an explicit `.png` path.
        let prefer_jpeg = !opts
            .image_format
            .as_deref()
            .is_some_and(|f| f.trim().eq_ignore_ascii_case("png"))
            && !opts
                .output_path
                .as_deref()
                .is_some_and(|p| p.trim().to_ascii_lowercase().ends_with(".png"));

        let region_opt = opts.region;
        let mode = ElementsMode::parse(opts.elements_mode.as_deref().unwrap_or("auto"))?;
        let ocr_lang = opts.ocr_lang.clone();
        let draw_grid = opts.grid;
        let grid_step = opts.grid_step.unwrap_or(100);
        let draw_som = opts.som;

        // Phase 0: Capture screenshot first (avoids contending on the single `ProtocolSession`
        // mutex inside `IosCoreDeviceBackend`, which would otherwise burn `read_ax`'s timeout
        // while waiting for `screenshot` to release the session lock).
        let wants_stream = matches!(
            opts.method
                .as_deref()
                .map(|m| m.trim().to_ascii_lowercase())
                .as_deref(),
            Some("stream" | "live_stream" | "live_hevc_stream" | "hevc")
        );
        let mut used_live_stream = false;
        let raw_png = if opts.wait_stable {
            let timeout = parse_validated_duration(
                "stable_timeout",
                opts.stable_timeout,
                DEFAULT_WAIT_STABLE_TIMEOUT,
                0.0,
                600.0,
            )?;
            let settle = parse_validated_duration(
                "stable_settle",
                opts.stable_settle,
                DEFAULT_WAIT_STABLE_SETTLE,
                0.0,
                60.0,
            )?;
            let poll = parse_validated_duration(
                "stable_poll_interval",
                opts.stable_poll_interval,
                DEFAULT_WAIT_STABLE_POLL_INTERVAL,
                0.01,
                60.0,
            )?;
            let thresh = opts
                .stable_threshold
                .unwrap_or(DEFAULT_WAIT_STABLE_THRESHOLD);
            if !thresh.is_finite() || !(0.0..=1.0).contains(&thresh) {
                return Err(CoreError::coded(
                    "INVALID_PARAMS",
                    format!(
                        "stable_threshold must be a finite number in 0.0..=1.0 (got {thresh:?})."
                    ),
                ));
            }
            let deadline = Instant::now() + timeout;
            let live_motion_active = self
                .backend
                .live_stream_health()
                .await
                .ok()
                .flatten()
                .is_some_and(|h| {
                    h.last_motion.is_some() && (h.stream_alive || h.last_frame_unix_ms.is_none())
                });
            let mut fast_path_bytes: Option<Vec<u8>> = None;
            if live_motion_active {
                let mut settled_since: Option<Instant> = None;
                let mut stream_died = false;
                while Instant::now() < deadline {
                    let health_opt = self.backend.live_stream_health().await.ok().flatten();
                    let Some(h) = health_opt else {
                        stream_died = true;
                        break;
                    };
                    if !h.stream_alive && h.last_frame_unix_ms.is_some() {
                        stream_died = true;
                        break;
                    }
                    let now_ms = crate::lifecycle::now_epoch_ms();
                    let idle_static_screen = h.stream_alive
                        && h.keyframes_seen >= 1
                        && h.last_frame_unix_ms.is_some_and(|ts| {
                            now_ms.saturating_sub(ts) >= settle.as_millis() as u64
                        });
                    let settled_now = h.motion_settled || idle_static_screen;
                    if settled_now {
                        let since = *settled_since.get_or_insert_with(Instant::now);
                        if since.elapsed() >= settle {
                            break;
                        }
                    } else {
                        settled_since = None;
                    }
                    let rem = deadline.saturating_duration_since(Instant::now());
                    if rem.is_zero() {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(40).min(rem)).await;
                }
                if !stream_died {
                    fast_path_bytes = Some(self.capture_fast_screenshot(prefer_jpeg).await?);
                }
            }
            if let Some(b) = fast_path_bytes {
                b
            } else {
                let mut cur_bytes = self.capture_fast_screenshot(prefer_jpeg).await?;
                let mut prev_rgb = decode_rgb(&cur_bytes)?;
                let mut stable_since: Option<Instant> = None;
                while Instant::now() < deadline {
                    let rem = deadline.saturating_duration_since(Instant::now());
                    if rem.is_zero() {
                        break;
                    }
                    tokio::time::sleep(poll.min(rem)).await;
                    let next_bytes = self.capture_fast_screenshot(prefer_jpeg).await?;
                    let next_rgb = decode_rgb(&next_bytes)?;
                    let diff = compute_visual_diff(
                        &prev_rgb,
                        &next_rgb,
                        DEFAULT_WAIT_STABLE_IGNORE_TOP_RATIO,
                        12,
                    )?;
                    cur_bytes = next_bytes;
                    prev_rgb = next_rgb;
                    if diff.changed_pixel_ratio < thresh {
                        let since = *stable_since.get_or_insert_with(Instant::now);
                        if since.elapsed() >= settle {
                            break;
                        }
                    } else {
                        stable_since = None;
                    }
                }
                cur_bytes
            }
        } else if wants_stream {
            if let Some(bytes) = self.capture_live_stream_screenshot(prefer_jpeg).await {
                used_live_stream = true;
                bytes
            } else {
                self.capture_fast_screenshot(prefer_jpeg).await?
            }
        } else {
            self.capture_fast_screenshot(prefer_jpeg).await?
        };

        let wants_jpeg_disk = opts.output_path.as_deref().is_some_and(|p| {
            let lower = p.trim().to_ascii_lowercase();
            lower.ends_with(".jpg") || lower.ends_with(".jpeg")
        });
        let jpeg_disk_quality = opts.image_quality.unwrap_or(85).clamp(1, 100);

        // Zero-decode fast path for `ElementsMode::None` when no overlays, cropping, JPEG
        // transcode, or inline image encoding are requested: parse the 26-byte PNG IHDR header
        // directly instead of decoding 4+ MB PNG pixels into an 11 MB `RgbImage`.
        let fast_none_ihdr = if mode == ElementsMode::None
            && !opts.include_image
            && !draw_grid
            && !draw_som
            && region_opt.is_none()
            && !wants_jpeg_disk
        {
            parse_8bit_png_ihdr(&raw_png)
        } else {
            None
        };

        let (
            full_w,
            full_h,
            elements,
            engine_name,
            mut warnings,
            ax_screen_opt,
            fg_bundle_for_history,
            rendered_png,
            final_img_opt,
            screen_moving,
            ax_screenshot_skew_ms,
        ) = if let Some((iw, ih)) = fast_none_ihdr {
            (
                iw,
                ih,
                Vec::new(),
                "none".to_string(),
                Vec::new(),
                None,
                None,
                raw_png,
                None,
                false,
                None,
            )
        } else {
            // Phase 1: Overlap CPU image decode + blank-frame detection with bounded RemoteAX fetch
            // Single-decode pipeline (`W1-4`): decode the captured PNG ONCE into an 8-bit `RgbImage`
            // (normalizing 16-bit Display P3 PNGs automatically), reuse that buffer across blank-frame
            // detection, ROI cropping, ONNX Vision/OCR, OTP redaction, AX wireframe synthesis, grid,
            // SoM markup, and inline budget encoding without redundant PNG encode/decode roundtrips.
            let shot_done_at = Instant::now();
            type DecodedObserveTuple = (u32, u32, image::RgbImage, Option<Vec<u8>>, i32, i32, bool);
            let decode_fut =
                tokio::task::spawn_blocking(move || -> CoreResult<DecodedObserveTuple> {
                    let img = image::load_from_memory(&raw_png)
                        .map_err(|e| CoreError::Vision(e.into()))?;
                    let (full_w, full_h) = (img.width(), img.height());
                    let is_high_bit_depth = is_high_bit_depth_image(&img);
                    let full_rgb = img.into_rgb8();
                    let is_blank_real_frame = if full_w >= 64 && full_h >= 64 {
                        let step_x = (full_w / 16).max(1);
                        let step_y = (full_h / 16).max(1);
                        let mut min_luma = 255u8;
                        let mut max_luma = 0u8;
                        let mut y = 0;
                        while y < full_h {
                            let mut x = 0;
                            while x < full_w {
                                let p = full_rgb.get_pixel(x, y).0;
                                let luma = ((u16::from(p[0]) * 77
                                    + u16::from(p[1]) * 150
                                    + u16::from(p[2]) * 29)
                                    >> 8) as u8;
                                min_luma = min_luma.min(luma);
                                max_luma = max_luma.max(luma);
                                x += step_x;
                            }
                            y += step_y;
                        }
                        max_luma.saturating_sub(min_luma) <= 6
                    } else {
                        false
                    };
                    let (work_rgb, reusable_raw_png, offset_x, offset_y) =
                        if let Some(reg) = region_opt {
                            let (cropped, [cx, cy, _, _]) = crop_region(
                                &image::DynamicImage::ImageRgb8(full_rgb),
                                reg.x,
                                reg.y,
                                reg.width,
                                reg.height,
                            )?;
                            (cropped.into_rgb8(), None, cx as i32, cy as i32)
                        } else {
                            // Reuse the original bytes when unmutated ONLY if already 8-bit so
                            // 16-bit Display P3 screenshots are always normalized down to 8-bit.
                            let reusable = (!is_high_bit_depth).then_some(raw_png);
                            (full_rgb, reusable, 0, 0)
                        };
                    Ok((
                        full_w,
                        full_h,
                        work_rgb,
                        reusable_raw_png,
                        offset_x,
                        offset_y,
                        is_blank_real_frame,
                    ))
                });
            let ax_fut = async {
                if matches!(
                    mode,
                    ElementsMode::None | ElementsMode::Vision | ElementsMode::Ocr
                ) {
                    return None;
                }
                match self
                    .probe_ax_fast_normalized(
                        Some(Duration::from_millis(1500)),
                        Duration::from_millis(1800),
                    )
                    .await
                {
                    Ok((_, screen)) if !screen.elements.is_empty() => {
                        let skew_ms = shot_done_at.elapsed().as_millis() as u64;
                        Some((screen, skew_ms))
                    }
                    _ => None,
                }
            };
            let (decode_res, ax_pair_opt) = tokio::join!(decode_fut, ax_fut);
            let (
                full_w,
                full_h,
                work_rgb,
                reusable_raw_png,
                offset_x,
                offset_y,
                is_blank_real_frame,
            ) = decode_res.map_err(|e| {
                CoreError::coded("INTERNAL", format!("Image decode task panicked: {e}"))
            })??;

            let mut warnings = Vec::new();
            let ax_screenshot_skew_ms = ax_pair_opt.as_ref().map(|(_, ms)| *ms);
            let screen_moving = ax_screenshot_skew_ms.is_some_and(|ms| ms > 1200);
            if let Some(ms) = ax_screenshot_skew_ms
                && screen_moving
            {
                warnings.push(format!(
                    "AX tree arrived {ms}ms after screenshot (screen may have been moving)."
                ));
            }
            let mut ax_screen_opt = ax_pair_opt.map(|(scr, _)| scr);

            // Phase 1.5: Convert AX tree into pixel-space `UiElement`s first (so Phase 3 can locate
            // OTP bounding boxes for pixel black-boxing), then scrub OTPs in-place before caching
            // `last_ax_elements` or staging `ax_screen` into trajectory artifacts.
            let mut ax_ui_elements: Vec<UiElement> = Vec::new();
            let mut fg_bundle_for_history: Option<String> = None;
            if let Some(ax_screen) = ax_screen_opt.as_mut() {
                let fg_bundle = ax_screen.apps.iter().find_map(|a| {
                    a.bundle_id
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(ToString::to_string)
                });
                fg_bundle_for_history = fg_bundle.clone();
                ax_ui_elements = ax_screen_to_ui_elements(ax_screen, full_w, full_h);
                scrub_otp_in_ax_elements(&mut ax_screen.elements);
                {
                    let mut st = self.state.lock().await;
                    st.last_ax_elements = ax_screen.elements.clone();
                    if fg_bundle.is_some() {
                        st.last_foreground_bundle = fg_bundle;
                    }
                }
                if let Some(reg) = region_opt {
                    let rx1 = reg.x as i32;
                    let ry1 = reg.y as i32;
                    let rx2 = reg.x.saturating_add(reg.width) as i32;
                    let ry2 = reg.y.saturating_add(reg.height) as i32;
                    ax_ui_elements.retain(|el| {
                        el.center.x >= rx1
                            && el.center.x <= rx2
                            && el.center.y >= ry1
                            && el.center.y <= ry2
                    });
                    for (i, el) in ax_ui_elements.iter_mut().enumerate() {
                        el.ref_id = format!("@e{}", i + 1);
                    }
                }
            }

            // Phase 2: Sub-second `observe(auto)` fast path (`C2.6`):
            // - `None` / `Ax`: skip CPU Vision/OCR completely.
            // - `Auto`: if full-screen (`region_opt.is_none()`) AND (`>= 3` body labeled AX elements OR
            //   the screenshot is a solid blank/sleeping/DRM frame where CPU OCR would waste 2–30s
            //   scanning solid black pixels), skip full-screen CPU `extract_elements` completely.
            // - `Hybrid` / `Vision` / `Ocr` (or `Auto` with sparse AX `< 3` on a non-blank frame):
            //   run `extract_elements_nonblocking_local_rgb` directly on the decoded `RgbImage`
            //   (and fuse with AX only for `Auto`/`Hybrid`).
            let status_bar_cutoff = if region_opt.is_none() {
                (f64::from(full_h) * 0.045) as i32
            } else {
                0
            };
            let labeled_ax_count = ax_ui_elements
                .iter()
                .filter(|e| {
                    !e.label.trim().is_empty()
                        && (status_bar_cutoff == 0
                            || e.bounds.y + e.bounds.height > status_bar_cutoff)
                })
                .count();
            let use_ax_fast_path =
                mode == ElementsMode::Auto && region_opt.is_none() && labeled_ax_count >= 3;
            let skip_blank_auto_ocr =
                mode == ElementsMode::Auto && region_opt.is_none() && is_blank_real_frame;

            let (work_rgb, reusable_raw_png, mut elements, engine_name) = if mode
                == ElementsMode::None
            {
                (work_rgb, reusable_raw_png, Vec::new(), "none".to_string())
            } else if mode == ElementsMode::Ax {
                (
                    work_rgb,
                    reusable_raw_png,
                    ax_ui_elements.clone(),
                    "ax".to_string(),
                )
            } else if use_ax_fast_path {
                (
                    work_rgb,
                    reusable_raw_png,
                    ax_ui_elements.clone(),
                    "ax_fast".to_string(),
                )
            } else if skip_blank_auto_ocr {
                (
                    work_rgb,
                    reusable_raw_png,
                    ax_ui_elements.clone(),
                    "blank_screen".to_string(),
                )
            } else {
                // Non-blocking local-only ONNX OCR path (`C2.6` / `W1-4` / `W1-5`):
                // - Passes the already-decoded `RgbImage` straight to `recognize_with_onnx_local_only_rgb`
                //   (zero PNG re-decode, parallel OCR + AetherUI on per-model session locks).
                // - If weights are missing or corrupt, spawns a single-flight background prefetch
                //   (`tokio::spawn`) and falls back immediately without blocking `observe()`.
                #[cfg(feature = "onnx")]
                maybe_prefetch_onnx_ocr_models_nonblocking(mode);

                let prefer_semantic_roles = mode == ElementsMode::Vision || labeled_ax_count < 3;
                let skip_icon_detector = opts.skip_icon_detector || mode == ElementsMode::Ocr;
                let (
                    work_rgb,
                    reusable_raw_png,
                    mut ocr_elements,
                    ocr_engine,
                    ocr_warnings,
                    needs_bg_prefetch,
                ) = tokio::task::spawn_blocking(move || -> CoreResult<_> {
                    let ocr_opts = OcrOptions {
                        lang: ocr_lang,
                        offset_x,
                        offset_y,
                        prefer_semantic_roles,
                        skip_icon_detector,
                        ..Default::default()
                    };
                    let (els, eng, needs_prefetch) = extract_elements_nonblocking_local_rgb(
                        &work_rgb,
                        reusable_raw_png.as_deref(),
                        mode,
                        &ocr_opts,
                    )?;
                    let mut warns = Vec::new();
                    if eng == "none" {
                        let tess = detect_tesseract_info(None);
                        let vision = detect_vision_info(None);
                        if let Some(hint) = ocr_unavailable_hint(&tess, &vision) {
                            warns.push(hint);
                        }
                    } else if eng == "tesseract" {
                        let tess = detect_tesseract_info(None);
                        let vision = detect_vision_info(None);
                        if let Some(warn) = ocr_degraded_warning(&tess, &vision) {
                            tracing::warn!("{warn}");
                            warns.push(warn);
                        }
                    }
                    Ok((
                        work_rgb,
                        reusable_raw_png,
                        els,
                        eng.to_string(),
                        warns,
                        needs_prefetch,
                    ))
                })
                .await
                .map_err(|e| CoreError::coded("INTERNAL", format!("OCR task panicked: {e}")))??;
                #[cfg(feature = "onnx")]
                if needs_bg_prefetch {
                    maybe_prefetch_onnx_ocr_models_nonblocking(mode);
                }
                #[cfg(not(feature = "onnx"))]
                let _ = needs_bg_prefetch;
                warnings.extend(ocr_warnings);

                if let Some(ax_screen) = ax_screen_opt.as_ref() {
                    if !ax_ui_elements.is_empty() && !ocr_elements.is_empty() {
                        if is_blank_real_frame {
                            let wf_fused = fuse_ax_and_ocr(
                                &ax_ui_elements,
                                &ocr_elements,
                                &FusionOptions {
                                    containment_threshold: Some(0.75),
                                    ..FusionOptions::default()
                                },
                            );
                            ax_ui_elements = wf_fused.into_ui_elements();
                        }
                        enrich_vision_elements_with_ax(
                            &mut ocr_elements,
                            ax_screen,
                            full_w,
                            full_h,
                            region_opt,
                        );
                    } else if !ax_ui_elements.is_empty() && ocr_elements.is_empty() {
                        ocr_elements = ax_ui_elements.clone();
                    } else {
                        enrich_vision_elements_with_ax(
                            &mut ocr_elements,
                            ax_screen,
                            full_w,
                            full_h,
                            region_opt,
                        );
                    }
                }
                (work_rgb, reusable_raw_png, ocr_elements, ocr_engine)
            };

            // Phase 2.2: Recover 1–2 missing bottom tab-bar slots on full-screen portrait frames
            // before SoM badge rendering.
            if region_opt.is_none()
                && mode != ElementsMode::None
                && !elements.is_empty()
                && !is_blank_real_frame
            {
                recover_bottom_tab_bar_slots(&mut elements, full_w as i32, full_h as i32);
            }

            // Phase 2.3: Stabilize @eN refs across consecutive observations on the same screen
            // so SoM badges and element-level +/-/~ diffs keep consistent identities.
            {
                let mut st = self.state.lock().await;
                let prev_els = st.last_observation.as_ref().map(|o| o.elements.clone());
                stabilize_element_refs(prev_els.as_deref(), &mut elements, &mut st.next_ref_seq);
            }

            // Phase 3: In-memory CJK + English OTP redaction, DRM blank-screen AX wireframe
            // synthesis (`>= 3` labeled AX elements), optional grid + Cobalt SoM markup, and
            // single final PNG encode (zero re-encode when unmutated 8-bit full-screen).
            type RenderedObserveTuple = (Vec<UiElement>, Vec<u8>, image::DynamicImage, usize, bool);
            let (elements, rendered_png, final_img, otp_redacted_count, wireframe_synthesized) =
                tokio::task::spawn_blocking(move || -> CoreResult<RenderedObserveTuple> {
                    let mut rgb = work_rgb;
                    let mut mutated = false;

                    // 1. Redact OTP digits directly on the in-memory RGB pixels AND scrub OTP
                    //    text from elements BEFORE saving to disk or encoding inline image.
                    let otp_cfg = OtpRedactionConfig::default();
                    let otp_local_elements: Vec<UiElement> = if offset_x != 0 || offset_y != 0 {
                        elements
                            .iter()
                            .map(|el| el.clone().with_offset(-offset_x, -offset_y))
                            .collect()
                    } else {
                        elements.clone()
                    };
                    let otp_report =
                        redact_otp_boxes_in_rgb(&mut rgb, &otp_local_elements, &otp_cfg);
                    if otp_report.redacted_count > 0 {
                        mutated = true;
                    }
                    scrub_otp_in_elements(&mut elements, &otp_cfg);
                    if !ax_ui_elements.is_empty() {
                        scrub_otp_in_elements(&mut ax_ui_elements, &otp_cfg);
                    }

                    // 2. Detect DRM/blank screen on `&rgb` and lazily promote to `RgbaImage`
                    //    only when wireframe, grid, or SoM overlays actually draw.
                    let mut wireframe_synthesized = false;
                    let mut rgba_opt: Option<image::RgbaImage> = None;
                    if !ax_ui_elements.is_empty() {
                        let wf_local_elements: Vec<UiElement> = if offset_x != 0 || offset_y != 0 {
                            ax_ui_elements
                                .iter()
                                .map(|el| el.clone().with_offset(-offset_x, -offset_y))
                                .collect()
                        } else {
                            ax_ui_elements
                        };
                        let wf_cfg = WireframeConfig::default();
                        let status = detect_drm_blank_screen(&rgb, &wf_local_elements, &wf_cfg)?;
                        if status.should_synthesize {
                            let mut rgba = image::DynamicImage::ImageRgb8(rgb.clone()).into_rgba8();
                            render_ax_wireframe_rgba(&mut rgba, &wf_local_elements, &wf_cfg);
                            rgba_opt = Some(rgba);
                            wireframe_synthesized = true;
                            mutated = true;
                        }
                    }

                    // 3. Optional coordinate grid and Cobalt SoM markup directly in RGBA memory.
                    if draw_grid {
                        let rgba = rgba_opt.get_or_insert_with(|| {
                            image::DynamicImage::ImageRgb8(rgb.clone()).into_rgba8()
                        });
                        draw_coordinate_grid_rgba(rgba, grid_step)?;
                        mutated = true;
                    }
                    if draw_som && !elements.is_empty() {
                        let rgba = rgba_opt.get_or_insert_with(|| {
                            image::DynamicImage::ImageRgb8(rgb.clone()).into_rgba8()
                        });
                        // `elements` hold global screen coordinates for tapping; convert to crop-local
                        // coordinates before drawing overlays onto a cropped ROI canvas.
                        if offset_x != 0 || offset_y != 0 {
                            let local_elements: Vec<_> = elements
                                .iter()
                                .map(|el| el.clone().with_offset(-offset_x, -offset_y))
                                .collect();
                            draw_som_markup_rgba(rgba, &local_elements);
                        } else {
                            draw_som_markup_rgba(rgba, &elements);
                        }
                        mutated = true;
                    }

                    let final_img = match rgba_opt {
                        Some(rgba) => image::DynamicImage::ImageRgba8(rgba),
                        None => image::DynamicImage::ImageRgb8(rgb),
                    };

                    let png = if wants_jpeg_disk {
                        if !mutated
                            && let Some(raw) = reusable_raw_png
                            && raw.starts_with(&[0xFF, 0xD8])
                        {
                            raw
                        } else {
                            let rgb8 = final_img.to_rgb8();
                            let mut buf = Vec::with_capacity(256 * 1024);
                            let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(
                                &mut buf,
                                jpeg_disk_quality,
                            );
                            enc.encode_image(&rgb8)
                                .map_err(|e| CoreError::Vision(e.into()))?;
                            buf
                        }
                    } else if !mutated {
                        if let Some(raw) = reusable_raw_png {
                            raw
                        } else {
                            let mut buf = std::io::Cursor::new(Vec::new());
                            final_img
                                .write_to(&mut buf, image::ImageFormat::Png)
                                .map_err(|e| CoreError::Vision(e.into()))?;
                            buf.into_inner()
                        }
                    } else {
                        let mut buf = std::io::Cursor::new(Vec::new());
                        final_img
                            .write_to(&mut buf, image::ImageFormat::Png)
                            .map_err(|e| CoreError::Vision(e.into()))?;
                        buf.into_inner()
                    };

                    Ok((
                        elements,
                        png,
                        final_img,
                        otp_report.redacted_count,
                        wireframe_synthesized,
                    ))
                })
                .await
                .map_err(|e| {
                    CoreError::coded("INTERNAL", format!("Vision render task panicked: {e}"))
                })??;
            if otp_redacted_count > 0 {
                warnings.push(format!(
                "Redacted {otp_redacted_count} OTP/verification code region(s) from screenshot and elements."
            ));
            }
            if wireframe_synthesized {
                warnings.push("Synthesized AX wireframe overlay on DRM/blank screen.".to_string());
            }
            (
                full_w,
                full_h,
                elements,
                engine_name,
                warnings,
                ax_screen_opt,
                fg_bundle_for_history,
                rendered_png,
                Some(final_img),
                screen_moving,
                ax_screenshot_skew_ms,
            )
        };

        // Save screenshot inside private runtime dir with matching extension (`.jpg` vs `.png`)
        let shots_dir = self.runtime_dir.join("screenshots");
        std::fs::create_dir_all(&shots_dir)?;
        let fallback_ext = if rendered_png.starts_with(&[0xFF, 0xD8]) {
            "jpg"
        } else {
            "png"
        };
        let fallback_name = format!("obs-{}.{fallback_ext}", uuid::Uuid::new_v4());
        let (screenshot_path, strip_warning) =
            resolve_runtime_output_path(opts.output_path.as_deref(), &shots_dir, &fallback_name);
        if let Some(warn_msg) = strip_warning {
            warnings.push(warn_msg);
        }
        write_0600_bytes(&screenshot_path, &rendered_png)?;
        if self.trajectory.is_enabled() {
            let lease_snap = self.control_lock.active_lease_snapshot().ok().flatten();
            let halted = self.trajectory_halted_reason();
            self.trajectory.sync_with_lease(lease_snap.as_ref(), halted);
            let mime = if fallback_ext == "jpg" {
                "image/jpeg"
            } else {
                "image/png"
            };
            let (art_w, art_h) =
                image_dimensions_from_bytes(&rendered_png).unwrap_or((full_w, full_h));
            self.trajectory.stage_artifact(
                "screenshot",
                "observe",
                fallback_ext,
                mime,
                &rendered_png,
                Some(art_w),
                Some(art_h),
            );
            let ax_payload = serde_json::json!({
                "width": full_w,
                "height": full_h,
                "elements_engine": engine_name,
                "elements": elements,
                "ax_screen": ax_screen_opt,
                "warnings": warnings,
            });
            self.trajectory
                .stage_json_artifact("ax_tree", "observe_elements", &ax_payload);
        }

        let scale = if let Some(ax_scr) = ax_screen_opt.as_ref().filter(|s| s.width >= 1.0) {
            f64::from(full_w) / ax_scr.width
        } else {
            self.state
                .lock()
                .await
                .last_geometry
                .as_ref()
                .map(|g| {
                    if g.width == full_w && g.height == full_h {
                        g.scale
                    } else if g.point_width() > 0 {
                        f64::from(full_w) / f64::from(g.point_width())
                    } else {
                        g.scale
                    }
                })
                .unwrap_or_else(|| if full_w.min(full_h) >= 1000 { 3.0 } else { 2.0 })
        };
        let prev_orientation = self
            .state
            .lock()
            .await
            .last_geometry
            .as_ref()
            .map(|g| g.orientation.clone());
        let orientation = if full_w > full_h {
            match prev_orientation.as_deref() {
                Some("landscape_right") => "landscape_right",
                Some("landscape_left") => "landscape_left",
                _ => "landscape_left",
            }
        } else {
            match prev_orientation.as_deref() {
                Some("portrait_upside_down") => "portrait_upside_down",
                _ => "portrait",
            }
        };
        let screen_geom = ScreenGeometry::new(full_w, full_h, orientation, scale)?;
        let obs_geom = ObservationGeometry {
            width: full_w,
            height: full_h,
            source_width: full_w,
            source_height: full_h,
            orientation: orientation.to_string(),
        };

        let (obs_id, sha) = make_observation_id(&rendered_png);
        let ts = chrono::Utc::now().to_rfc3339();
        let method_name = if used_live_stream {
            "live_hevc_stream".to_string()
        } else {
            opts.method
                .clone()
                .unwrap_or_else(|| "screencapture".into())
        };
        let record = ObservationRecord {
            observation_id: obs_id.clone(),
            image_sha256: sha.clone(),
            screenshot_path: screenshot_path.to_string_lossy().into_owned(),
            geometry: obs_geom.clone(),
            capture_method: method_name.clone(),
            captured_at: ts.clone(),
            elements: elements.clone(),
        };

        let row_anchors = if let Some(ax_screen) = ax_screen_opt.as_ref() {
            build_row_anchors_for_elements(&elements, ax_screen, full_w, full_h)
        } else {
            HashMap::new()
        };

        let diff = {
            let mut st = self.state.lock().await;
            let d = if opts.include_diff {
                Some(diff_observations(st.last_observation.as_ref(), &record))
            } else {
                None
            };
            st.last_observation = Some(record);
            st.last_geometry = Some(screen_geom.clone());
            st.last_row_anchors = row_anchors;
            st.observation_generation = st.observation_generation.wrapping_add(1);
            st.observation_valid = true;
            d
        };

        let inline_image = if opts.include_image {
            let final_img = final_img_opt
                .ok_or_else(|| CoreError::coded("INTERNAL", "missing decoded image for inline"))?;
            let fmt = opts
                .image_format
                .as_deref()
                .unwrap_or(DEFAULT_INLINE_IMAGE_FORMAT);
            let quality = opts.image_quality.unwrap_or(DEFAULT_INLINE_IMAGE_QUALITY);
            let preferred_format = if fmt.eq_ignore_ascii_case("png") {
                ScreenshotFormat::Png
            } else {
                ScreenshotFormat::Jpeg
            };
            let max_dim = if opts.point_coords {
                let pt_longest = screen_geom.point_width().max(screen_geom.point_height());
                opts.max_dim
                    .map(|m| m.min(pt_longest))
                    .unwrap_or(pt_longest)
            } else {
                opts.max_dim.unwrap_or(DEFAULT_INLINE_IMAGE_MAX_DIM)
            };
            let budget_cfg = ScreenshotBudgetConfig {
                max_bytes: MAX_RAW_SCREENSHOT_BYTES,
                max_dim,
                preferred_format,
                initial_jpeg_quality: quality,
                fast_filter: true,
            };
            let encoded = enforce_image_budget(&final_img, &budget_cfg)?;
            Some(encoded.to_inline_image_block())
        } else {
            None
        };

        self.reconcile_takeover_guard();
        self.takeover_guard.record_observe_success();
        self.taint.record_fresh_observe(&obs_id);

        let active_alert = ax_screen_opt.as_ref().and_then(detect_active_alert);

        let obs = PhoneObservation {
            ok: true,
            observation_id: obs_id,
            timestamp: ts,
            method: method_name,
            elements_engine: engine_name,
            geometry: obs_geom,
            element_count: elements.len(),
            elements,
            screenshot_path: screenshot_path.to_string_lossy().into_owned(),
            screenshot_sha256: sha,
            diff,
            inline_image,
            warnings,
            screen_moving,
            ax_screenshot_skew_ms,
            active_alert,
        };
        let fp = ScreenFingerprint::from_observation(&obs, fg_bundle_for_history);
        self.screen_history.record_screen(fp);
        Ok(obs)
    }

    /// Execute a single input or lifecycle action with full policy, stale-screen,
    /// banner/call guards, target resolution, and optional `observe_after`.
    pub async fn act(&self, req: &PhoneAction) -> CoreResult<Value> {
        if self.trajectory.is_enabled() && !current_call_context().in_outer_step {
            let lease_snap = self.control_lock.active_lease_snapshot().ok().flatten();
            let halted = self.trajectory_halted_reason();
            self.trajectory
                .check_lease_expiry(lease_snap.as_ref(), halted);
            let tok = if halted.is_none() {
                self.trajectory
                    .begin_step("direct", None, lease_snap.as_ref())
            } else {
                None
            };
            let req_val = serde_json::to_value(req).unwrap_or(Value::Null);
            let ctx = TrajectoryCallContext {
                in_outer_step: true,
                source: "direct",
                parent_seq: self.trajectory.current_next_seq(),
                step_id: tok.as_ref().map(|t| t.step_id()),
                suppress_unchanged_screenshots: false,
            };
            let res = TRAJECTORY_CALL_CONTEXT
                .scope(ctx, self.act_inner(req, false))
                .await;
            match &res {
                Ok(val) => {
                    self.trajectory.finish_step(
                        tok,
                        StepRecordInput {
                            method: "act".to_string(),
                            peer_pid: None,
                            peer_uid: None,
                            mcp_meta: None,
                            request: req_val,
                            ok: true,
                            error_code: None,
                            error_message: None,
                            response: Some(val.clone()),
                        },
                    );
                }
                Err(err) => {
                    self.trajectory.finish_step(
                        tok,
                        StepRecordInput {
                            method: "act".to_string(),
                            peer_pid: None,
                            peer_uid: None,
                            mcp_meta: None,
                            request: req_val,
                            ok: false,
                            error_code: Some(err.code().to_string()),
                            error_message: Some(err.to_string()),
                            response: None,
                        },
                    );
                }
            }
            return res;
        }
        self.act_inner(req, false).await
    }

    async fn act_inner(&self, req: &PhoneAction, in_batch: bool) -> CoreResult<Value> {
        self.check_admitted_async(req.session_key.as_deref())
            .await?;

        let raw_action = req
            .action
            .as_deref()
            .or(req.kind.as_deref())
            .ok_or_else(|| CoreError::coded("INVALID_PARAMS", "action (or kind) is required"))?;
        let action = normalize_action_name(raw_action);

        // Read-only clipboard inspection short-circuits before takeover/pause/control-lock gates.
        if action == "clipboard_get" {
            return self.clipboard_get().await;
        }

        // 1. Resolve target device UDID.
        let udid = self.resolve_device_udid().await;

        // 2. Cross-process pause reconciliation + Human Takeover / Handback observation-epoch guard.
        self.reconcile_takeover_guard();
        self.takeover_guard.check_mutating_action(action)?;

        // 4. Session taint guard.
        if let Err(err) = self.taint.check_mutating_allowed(action) {
            self.journal.record(
                action,
                req.request_id.clone(),
                ActionEffect::NotSent,
                "blocked by session taint",
                Some(err.code().to_string()),
                None,
            );
            return Err(err);
        }

        // 5. Enforce pause and read-only mode BEFORE idempotency replay so paused/read-only
        //    or different-session callers can never replay cached mutating responses.
        let (paused, pause_reason) = self.policy.is_paused();
        if paused && !crate::policy::READ_ONLY_ACTIONS.contains(&action) {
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
        if !self.policy.allow_control && !crate::policy::READ_ONLY_ACTIONS.contains(&action) {
            return Err(CoreError::with_details(
                "CONTROL_DISABLED",
                format!(
                    "Action {action:?} blocked: running in read-only mode. Pass --allow-control or set {}=1.",
                    crate::policy::CONTROL_ENV_VAR
                ),
                None,
                serde_json::json!({ "action": action, "env_var": crate::policy::CONTROL_ENV_VAR }),
            ));
        }

        let session_id = req
            .session_key
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("default")
            .to_string();
        let scoped_request_id = req
            .request_id
            .as_deref()
            .map(|rid| format!("{session_id}:{rid}"));
        if let Some(ref scoped_rid) = scoped_request_id
            && let Some(cached) = self.policy.lookup_idempotent(scoped_rid)
        {
            return Ok(cached);
        }

        // Validate `observe_delay` upfront so non-finite / negative values fail closed with
        // `INVALID_PARAMS` before consuming any approval cards or dispatching input.
        let validated_observe_delay = if req.observe_delay.is_some() || req.observe_after {
            Some(parse_validated_duration(
                "observe_delay",
                req.observe_delay,
                0.4,
                0.0,
                60.0,
            )?)
        } else {
            None
        };

        // Stale-screen guard
        if let Some(ref want_obs) = req.observation_id {
            let latest = self
                .state
                .lock()
                .await
                .last_observation
                .as_ref()
                .map(|o| o.observation_id.clone());
            if latest.as_deref() != Some(want_obs.as_str()) {
                return Err(CoreError::with_details(
                    "STALE_OBSERVATION",
                    format!(
                        "observation_id {want_obs:?} is stale (latest: {latest:?}); call observe again."
                    ),
                    None,
                    serde_json::json!({
                        "expected_observation_id": want_obs,
                        "latest_observation_id": latest,
                    }),
                ));
            }
        }

        let req_val = serde_json::to_value(req)?;
        let approval_args = Self::strip_transient_approval_fields(&req_val);
        let require_human = self.policy.require_human_approval || req.require_human_approval;
        let lease_id = self.current_lease_binding_id(req.session_key.as_deref());

        let (foreground_bundle, cached_ax_elements, live_ax_ok) =
            self.resolve_foreground_context_detailed().await;

        // Single non-batch `Home` 3s escape (`#6367`): when a hung foreground app prevents live
        // AX reads, allow a single non-batch `home` press ONLY if the cached observation did not
        // show a lock screen and lightweight daemon `status()` (no app AX read) explicitly
        // confirms unlocked within `HOME_ESCAPE_LOCK_TIMEOUT` (3s). Batch `home` stays refused.
        let mut home_escape_verified = false;
        if action == "home" && !live_ax_ok && !self.policy.dry_run {
            if in_batch {
                let err = CoreError::with_hint(
                    "FOREGROUND_UNREADABLE",
                    "Batched `home` refused: foreground app accessibility tree is unresponsive.",
                    "Issue a standalone single `home` press outside a batch to escape a hung app.",
                );
                self.journal.record(
                    action,
                    req.request_id.clone(),
                    ActionEffect::NotSent,
                    err.to_string(),
                    Some(err.code().to_string()),
                    None,
                );
                return Err(err);
            }
            if !req.allow_while_locked {
                let cached_locked = if cached_ax_elements.is_empty() {
                    None
                } else {
                    classify_lock_from_ax(&AxScreen {
                        width: 0.0,
                        height: 0.0,
                        apps: Vec::new(),
                        elements: cached_ax_elements.clone(),
                        element_count: cached_ax_elements.len(),
                    })
                };
                if cached_locked == Some(true) {
                    let err = CoreError::with_hint(
                        "DEVICE_LOCKED",
                        "home escape refused: last observation showed the lock screen",
                        "Unlock the iPhone or pass allow_while_locked=true.",
                    );
                    self.journal.record(
                        action,
                        req.request_id.clone(),
                        ActionEffect::NotSent,
                        err.to_string(),
                        Some(err.code().to_string()),
                        None,
                    );
                    return Err(err);
                }
                match tokio::time::timeout(HOME_ESCAPE_LOCK_TIMEOUT, self.backend.status()).await {
                    Ok(Ok(info)) if info.locked == Some(false) => {
                        home_escape_verified = true;
                    }
                    Ok(Ok(info)) if info.locked == Some(true) => {
                        let err = CoreError::with_hint(
                            "DEVICE_LOCKED",
                            "home escape refused: the iPhone is locked",
                            "Unlock the iPhone (Face ID or passcode) or pass allow_while_locked=true.",
                        );
                        self.journal.record(
                            action,
                            req.request_id.clone(),
                            ActionEffect::NotSent,
                            err.to_string(),
                            Some(err.code().to_string()),
                            None,
                        );
                        return Err(err);
                    }
                    _ => {
                        let err = CoreError::with_hint(
                            "DEVICE_LOCK_UNKNOWN",
                            "home escape refused: foreground app is unresponsive and device lock state could not be confirmed unlocked within 3s.",
                            "Ensure the iPhone is unlocked and reachable, or pass allow_while_locked=true (CLI: --allow-while-locked).",
                        );
                        self.journal.record(
                            action,
                            req.request_id.clone(),
                            ActionEffect::NotSent,
                            err.to_string(),
                            Some(err.code().to_string()),
                            None,
                        );
                        return Err(err);
                    }
                }
            } else {
                home_escape_verified = true;
            }
        }

        // 6. Hidden secure keypad guard (blocks automation when >= 9 capture-proof digit keys are present).
        if !cached_ax_elements.is_empty() && !ControlPolicy::is_nav_escape_action(action, &req_val)
        {
            detect_hidden_secure_keypad(&cached_ax_elements)?;
        }

        // 7. Prevent accidental uninstall of Apple system apps.
        if action == "uninstall_app" {
            let target_bid = req
                .bundle_id
                .as_deref()
                .or(req.text.as_deref())
                .map(str::trim)
                .unwrap_or("");
            if target_bid.to_ascii_lowercase().starts_with("com.apple.") {
                return Err(CoreError::with_details(
                    "BLOCKED_SYSTEM_APP",
                    format!("Refusing to uninstall Apple system application {target_bid:?}."),
                    None,
                    serde_json::json!({ "bundle_id": target_bid }),
                ));
            }
        }

        // 8. Non-approval pre-flight checks BEFORE consuming any single-use `AllowOnce` card:
        //    rate-limit/rules, lock-screen guard, incoming-call guard, and parameter/target
        //    validation must not burn an operator's approval card on pre-flight rejection.
        let has_card = req
            .approval_card_id
            .as_deref()
            .map(str::trim)
            .is_some_and(|s| !s.is_empty());
        if has_card {
            let _ = self.policy.check_action(
                action,
                &req_val,
                foreground_bundle.as_deref(),
                true,
                false,
            )?;
        }

        if !self.policy.dry_run
            && (is_hid_touch_or_key_action(action) || matches!(action, "launch_app" | "open_url"))
        {
            if let Err(err) = self
                .ensure_input_unlocked(action, req.allow_while_locked)
                .await
            {
                let effect = classify_error_effect(&err, false);
                self.journal.record(
                    action,
                    req.request_id.clone(),
                    effect,
                    err.to_string(),
                    Some(err.code().to_string()),
                    None,
                );
                return Err(err);
            }
        }

        // Optional call guard before mutating gestures (and before consuming approval cards)
        if req.call_guard && !self.policy.dry_run {
            let png = self.capture_fast_screenshot(true).await?;
            let call = detect_incoming_call(&decode_rgb(&png)?);
            if call.detected {
                return Ok(serde_json::json!({
                    "ok": false,
                    "action": action,
                    "blocked_reason": "incoming_call_detected",
                    "call_detection": call,
                }));
            }
        }

        if has_card && !self.policy.dry_run {
            self.preflight_validate_action_before_card_consume(action, req)
                .await?;
        }

        let mut human_approved = self
            .approval_broker
            .check_preapproved(&session_id, &udid, action)
            .is_some();
        if let Some(card_id) = req
            .approval_card_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            match self.approval_broker.enforce_approval(
                card_id,
                &session_id,
                &udid,
                &lease_id,
                action,
                &approval_args,
            ) {
                Ok(_) => human_approved = true,
                Err(err) => {
                    if err.code() == "APPROVAL_TAKEOVER" {
                        self.policy.set_paused(
                            true,
                            Some("operator selected TakeOver on approval card".into()),
                        );
                        self.takeover_guard.on_takeover();
                    }
                    return Err(err);
                }
            }
        }
        let effective_confirm_risky = if require_human {
            human_approved
        } else {
            req.confirm_risky || human_approved
        };

        // 9. Policy check with actual live/cached foreground bundle ID ONLY (never trust
        //    caller-supplied `req.bundle_id` as the foreground app).
        let decision = self
            .policy
            .check_action(
                action,
                &req_val,
                foreground_bundle.as_deref(),
                effective_confirm_risky,
                has_card,
            )
            .map_err(|e| {
                self.issue_approval_card_for_error(
                    &session_id,
                    &udid,
                    &lease_id,
                    action,
                    &approval_args,
                    require_human,
                    e,
                )
            })?;

        // Risky label check on explicit label / ref
        if let Some(ref lbl) = req.label {
            self.policy
                .check_target_label_risk(Some(lbl), effective_confirm_risky)
                .map_err(|e| {
                    self.issue_approval_card_for_error(
                        &session_id,
                        &udid,
                        &lease_id,
                        action,
                        &approval_args,
                        require_human,
                        e,
                    )
                })?;
        }

        let mut extra = Map::new();
        if !decision.dry_run {
            if is_hid_touch_or_key_action(action) {
                self.touch_hid_stream_activity().await;
            }
            let dispatch_res: CoreResult<()> = async {
                match action {
                "home" => {
                    let hold = resolve_button_hold_ms(req.hold, HardwareButton::Home)?;
                    self.backend.press_button(HardwareButton::Home, hold).await?;
                    if home_escape_verified {
                        extra.insert("home_escape".into(), Value::Bool(true));
                    }
                }
                "press_button" => {
                    let btn = HardwareButton::parse(req.button.as_deref().unwrap_or(""))?;
                    let hold = resolve_button_hold_ms(req.hold, btn)?;
                    self.backend.press_button(btn, hold).await?;
                    extra.insert("hold_ms".into(), serde_json::json!(hold));
                }
                "press_key" => {
                    let key = req.key.as_deref().unwrap_or("");
                    self.backend.press_key(key, req.count.unwrap_or(1)).await?;
                }
                "rotate" => {
                    let dir = req.direction.as_deref().unwrap_or("right");
                    let orient = self.backend.rotate(dir).await?;
                    extra.insert("orientation".into(), Value::String(orient));
                }
                "launch_app" => {
                    let raw_bid = req
                        .bundle_id
                        .as_deref()
                        .or(req.text.as_deref())
                        .or(req.label.as_deref())
                        .unwrap_or("");
                    let (resolved_bid, resolved_app_name) = if raw_bid.trim().is_empty() {
                        (String::new(), None)
                    } else {
                        self.resolve_app_identifier(raw_bid).await?
                    };
                    let bid = resolved_bid.as_str();
                    extra.insert("bundle_id".into(), Value::String(resolved_bid.clone()));
                    if let Some(app_name) = resolved_app_name {
                        extra.insert(
                            "resolved_from_name".into(),
                            Value::String(raw_bid.trim().to_string()),
                        );
                        extra.insert("resolved_app_name".into(), Value::String(app_name));
                    }
                    let mut args = req.arguments.clone().unwrap_or_default();
                    if let Some(loc) = req
                        .locale
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        args.push("-AppleLanguages".to_string());
                        args.push(format!("({loc})"));
                        args.push("-AppleLocale".to_string());
                        args.push(loc.to_string());
                        extra.insert("locale".into(), Value::String(loc.to_string()));
                    }
                    let launch_started = Instant::now();
                    match self
                        .backend
                        .launch_app(bid, &args, req.kill_existing, req.environment.as_ref())
                        .await
                    {
                        Ok(pid) => {
                            extra.insert("pid".into(), Value::Number(pid.into()));
                            extra.insert(
                                "activation_ms".into(),
                                serde_json::json!(launch_started.elapsed().as_millis() as u64),
                            );
                        }
                        Err(err) => {
                            // Read-only 8s foreground settle on uncertain launch outcome (`#6349`).
                            // NEVER re-dispatches `launch_app`!
                            if classify_error_effect(&err, true).is_unknown()
                                && !bid.trim().is_empty()
                                && let Some((fg_bundle, pid_opt)) = self
                                    .verify_app_foreground_after_uncertain_launch(
                                        bid,
                                        OPEN_APP_VERIFY_TIMEOUT,
                                        OPEN_APP_VERIFY_POLL_INTERVAL,
                                    )
                                    .await
                            {
                                if let Some(pid) = pid_opt {
                                    extra.insert("pid".into(), Value::Number(pid.into()));
                                }
                                extra.insert(
                                    "foreground_bundle".into(),
                                    Value::String(fg_bundle),
                                );
                                extra.insert(
                                    "verified_by".into(),
                                    Value::String("foreground".to_string()),
                                );
                                extra.insert(
                                    "recovered_from".into(),
                                    Value::String(err.to_string()),
                                );
                                extra.insert(
                                    "activation_ms".into(),
                                    serde_json::json!(launch_started.elapsed().as_millis() as u64),
                                );
                            } else {
                                return Err(err);
                            }
                        }
                    }
                }
                "open_url" => {
                    let url = req
                        .uri
                        .as_deref()
                        .or(req.text.as_deref())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| {
                            CoreError::coded(
                                "INVALID_PARAMS",
                                "open_url requires a non-empty `uri` (or `text`) URL.",
                            )
                        })?;
                    let (_, scheme) = validate_url(url)?;
                    // Treat telephony/call schemes (`tel:`, `telprompt:`, `facetime:`, `facetime-audio:`)
                    // as risky call-guarded actions requiring `confirm_risky` / human approval.
                    if matches!(
                        scheme.as_str(),
                        "tel" | "telprompt" | "facetime" | "facetime-audio"
                    ) && !effective_confirm_risky
                    {
                        let base_err = CoreError::with_details(
                            "APPROVAL_REQUIRED",
                            format!(
                                "Opening call/FaceTime URL scheme {scheme:?} requires explicit owner approval (`confirm_risky=true`)."
                            ),
                            None,
                            serde_json::json!({ "scheme": scheme, "guard": "call_url_scheme" }),
                        );
                        return Err(self.issue_approval_card_for_error(
                            &session_id,
                            &udid,
                            &lease_id,
                            action,
                            &approval_args,
                            require_human,
                            base_err,
                        ));
                    }
                    // Resolve target bundle ID for custom URL schemes (via installation_proxy
                    // CFBundleURLTypes / Android resolve-activity / simctl listapps).
                    let is_ios_platform = matches!(self.backend.platform(), "ios" | "mock");
                    let mut pre_resolved_bundle = self
                        .backend
                        .resolve_url_bundle(url, req.bundle_id.as_deref())
                        .await?;
                    if pre_resolved_bundle.is_none() && is_ios_platform {
                        pre_resolved_bundle =
                            resolve_url_target_app(url, req.bundle_id.as_deref(), None)
                                .ok()
                                .map(|t| t.bundle_id);
                    }
                    let launch_bundle_hint = if is_ios_platform {
                        pre_resolved_bundle
                            .as_deref()
                            .or(req.bundle_id.as_deref())
                    } else {
                        req.bundle_id.as_deref()
                    };
                    let (resolved_bundle, pid) =
                        self.backend.open_url(url, launch_bundle_hint).await?;
                    extra.insert("url".into(), Value::String(url.to_string()));
                    extra.insert("bundle_id".into(), Value::String(resolved_bundle));
                    extra.insert("pid".into(), Value::Number(pid.into()));
                }
                "install_app" => {
                    let path_str = req
                        .local_path
                        .as_deref()
                        .or(req.text.as_deref())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| {
                            CoreError::coded(
                                "INVALID_PARAMS",
                                "install_app requires a non-empty `local_path` (or `text`).",
                            )
                        })?;
                    if !effective_confirm_risky {
                        let base_err = CoreError::coded(
                            "APPROVAL_REQUIRED",
                            "install_app is a risky device modification and requires confirm_risky=true or out-of-band human operator approval.",
                        );
                        return Err(self.issue_approval_card_for_error(
                            &session_id,
                            &udid,
                            &lease_id,
                            action,
                            &approval_args,
                            require_human,
                            base_err,
                        ));
                    }
                    let upgrade = req.upgrade.unwrap_or(true);
                    let install_res = self
                        .backend
                        .install_app(Path::new(path_str), upgrade)
                        .await?;
                    extra.insert("install".into(), install_res);
                }
                "uninstall_app" => {
                    let bid = req
                        .bundle_id
                        .as_deref()
                        .or(req.text.as_deref())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| {
                            CoreError::coded(
                                "INVALID_PARAMS",
                                "uninstall_app requires a non-empty `bundle_id`.",
                            )
                        })?;
                    if bid.to_ascii_lowercase().starts_with("com.apple.") {
                        return Err(CoreError::with_details(
                            "BLOCKED_SYSTEM_APP",
                            format!("Refusing to uninstall Apple system application {bid:?}."),
                            None,
                            serde_json::json!({ "bundle_id": bid }),
                        ));
                    }
                    if !effective_confirm_risky {
                        let base_err = CoreError::coded(
                            "APPROVAL_REQUIRED",
                            format!(
                                "uninstall_app({bid:?}) is destructive and requires confirm_risky=true or out-of-band human operator approval."
                            ),
                        );
                        return Err(self.issue_approval_card_for_error(
                            &session_id,
                            &udid,
                            &lease_id,
                            action,
                            &approval_args,
                            require_human,
                            base_err,
                        ));
                    }
                    self.backend.uninstall_app(bid).await?;
                    extra.insert("bundle_id".into(), Value::String(bid.to_string()));
                    extra.insert("uninstalled".into(), Value::Bool(true));
                }
                "set_location" => {
                    let (Some(lat), Some(lon)) = (req.latitude, req.longitude) else {
                        return Err(CoreError::coded(
                            "INVALID_PARAMS",
                            "set_location requires both `latitude` and `longitude`.",
                        ));
                    };
                    crate::backend::validate_coordinates(lat, lon)?;
                    self.backend.set_location(lat, lon).await?;
                    extra.insert("latitude".into(), serde_json::json!(lat));
                    extra.insert("longitude".into(), serde_json::json!(lon));
                }
                "clear_location" => {
                    self.backend.clear_location().await?;
                    extra.insert("location_cleared".into(), Value::Bool(true));
                }
                "set_appearance" => {
                    let style = req
                        .appearance
                        .as_deref()
                        .or(req.text.as_deref())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| {
                            CoreError::coded(
                                "INVALID_PARAMS",
                                "set_appearance requires `appearance` ('light' or 'dark').",
                            )
                        })?;
                    let applied = self.backend.set_appearance(style).await?;
                    extra.insert("appearance".into(), Value::String(applied));
                }
                "terminate_app" => {
                    let raw_bid = req
                        .bundle_id
                        .as_deref()
                        .or(req.text.as_deref())
                        .or(req.label.as_deref())
                        .unwrap_or("");
                    let (resolved_bid, resolved_app_name) = if raw_bid.trim().is_empty() {
                        (String::new(), None)
                    } else {
                        self.resolve_app_identifier(raw_bid).await?
                    };
                    extra.insert("bundle_id".into(), Value::String(resolved_bid.clone()));
                    if let Some(app_name) = resolved_app_name {
                        extra.insert(
                            "resolved_from_name".into(),
                            Value::String(raw_bid.trim().to_string()),
                        );
                        extra.insert("resolved_app_name".into(), Value::String(app_name));
                    }
                    let killed = self.backend.terminate_app(&resolved_bid).await?;
                    extra.insert("killed_pids".into(), serde_json::json!(killed));
                }
                "type_text" => {
                    let text = req.text.as_deref().unwrap_or("");
                    let (method, restore_warn) = self
                        .backend
                        .type_text_detailed(
                            text,
                            req.type_method.as_deref().unwrap_or("auto"),
                            req.clear,
                            req.submit,
                        )
                        .await?;
                    let allowed = if method == "pasteboard" {
                        self.settle_paste_permission().await?
                    } else {
                        false
                    };
                    extra.insert("type_method_used".into(), Value::String(method));
                    if let Some(warn) = restore_warn {
                        extra.insert("clipboard_restore_warning".into(), Value::String(warn));
                    }
                    if allowed {
                        extra.insert("paste_permission_allowed".into(), Value::Bool(true));
                    }
                }
                "fill" => {
                    let hold_secs = resolve_tap_hold_secs(req.hold)?;
                    let parsed_sel = req
                        .selector
                        .as_ref()
                        .map(parse_selector_value)
                        .transpose()?;
                    let need_full = parsed_sel.as_ref().is_some_and(Selector::needs_identifier);

                    let mut pre_meta = FillTargetMeta::default();
                    let mut pre_screen_sig: Option<String> = None;
                    let mut pre_seq: Option<u64> = None;
                    let mut tap_target: Option<(u16, u16, Option<String>, bool)> = None;

                    if let Some(ref sel) = parsed_sel {
                        if let Ok((seq, scr)) = self
                            .read_ax_normalized(Some(Duration::from_millis(1200)), need_full, false, false)
                            .await
                        {
                            pre_seq = Some(seq);
                            pre_screen_sig = Some(ax_screen_signature(&scr));
                            if let Ok((el, resolved_seq, resolved_scr, scrolled)) = self
                                .resolve_ax_element_safely(sel, Some((seq, scr)), need_full)
                                .await
                            {
                                pre_seq = Some(resolved_seq);
                                pre_meta = FillTargetMeta::from_element(&el);
                                pre_screen_sig = Some(ax_screen_signature(&resolved_scr));
                                if el.frame.is_some() {
                                    let (cx, cy) = select_fill_focus_tap_point(&el, &resolved_scr);
                                    let geom = self.ensure_geometry().await?;
                                    let (hx, hy) = to_oriented_hid_point(
                                        cx,
                                        cy,
                                        CoordinateSpace::Point,
                                        Some(&geom),
                                    )?;
                                    tap_target = Some((hx, hy, el.label.clone(), scrolled));
                                }
                            }
                        }
                    }

                    if tap_target.is_none() {
                        if let Some((hx, hy, resolved_lbl, scrolled)) =
                            self.resolve_optional_target_with_meta(req).await?
                        {
                            if pre_meta.label.is_none() {
                                pre_meta.label = resolved_lbl.clone();
                            }
                            tap_target = Some((hx, hy, resolved_lbl, scrolled));
                        }
                    }

                    if let Some((hx, hy, resolved_lbl, scrolled)) = tap_target {
                        self.policy
                            .check_target_label_risk(resolved_lbl.as_deref(), effective_confirm_risky)
                            .map_err(|e| {
                                self.issue_approval_card_for_error(
                                    &session_id,
                                    &udid,
                                    &lease_id,
                                    action,
                                    &approval_args,
                                    require_human,
                                    e,
                                )
                            })?;
                        if scrolled {
                            extra.insert(
                                "auto_scrolled_for_bottom_chrome".into(),
                                Value::Bool(true),
                            );
                        }
                        self.backend.tap_with_hold(hx, hy, hold_secs).await?;
                        tokio::time::sleep(Duration::from_millis(120)).await;
                    }
                    let text = req.text.as_deref().unwrap_or("");
                    // Defer Return/submit until verified readback passes when we have a selector target.
                    let verify_before_submit = req.submit && req.selector.is_some();
                    let (method, restore_warn) = self
                        .backend
                        .type_text_detailed(
                            text,
                            req.type_method.as_deref().unwrap_or("auto"),
                            req.clear,
                            req.submit && !verify_before_submit,
                        )
                        .await?;
                    let allowed = if method == "pasteboard" {
                        self.settle_paste_permission().await?
                    } else {
                        false
                    };
                    extra.insert("type_method_used".into(), Value::String(method));
                    if let Some(warn) = restore_warn {
                        extra.insert("clipboard_restore_warning".into(), Value::String(warn));
                    }
                    if allowed {
                        extra.insert("paste_permission_allowed".into(), Value::Bool(true));
                    }

                    // Post-fill bounded AX readback (`PUB-UX-08` tri-state value_changed & submit deferral).
                    if req.selector.is_some() {
                        let readback_deadline = Instant::now() + DEFAULT_INPUT_READBACK_TIMEOUT;
                        let mut after_scr_opt = self
                            .read_post_fill_ax(readback_deadline, pre_seq, need_full)
                            .await;

                        // If the first readback still shows the pre-fill value or missing target
                        // (e.g. UIKit/SwiftUI search bar still animating keyboard mount) and we have
                        // budget left, retry once after a short settle delay.
                        if let Some(ref first_scr) = after_scr_opt {
                            let first_val = resolve_post_fill_value(
                                first_scr,
                                &pre_meta,
                                parsed_sel.as_ref(),
                                text,
                            );
                            let needs_settle_retry = first_val.is_none()
                                || (pre_meta.value_before.is_some()
                                    && first_val == pre_meta.value_before);
                            let remaining =
                                readback_deadline.saturating_duration_since(Instant::now());
                            if needs_settle_retry && remaining > Duration::from_millis(450) {
                                tokio::time::sleep(Duration::from_millis(250)).await;
                                if let Some(retry_scr) = self
                                    .read_post_fill_ax(readback_deadline, pre_seq, need_full)
                                    .await
                                {
                                    after_scr_opt = Some(retry_scr);
                                }
                            }
                        }

                        let (mut after_val_raw, screen_changed, readback_failed) = match after_scr_opt {
                            Some(after_scr) => {
                                let after_sig = ax_screen_signature(&after_scr);
                                let sc = pre_screen_sig.as_ref().map(|b| *b != after_sig);
                                let matched = resolve_post_fill_value(
                                    &after_scr,
                                    &pre_meta,
                                    parsed_sel.as_ref(),
                                    text,
                                );
                                (matched, sc, false)
                            }
                            None => (None, None, true),
                        };

                        if let Some(obs_val) = after_val_raw.clone()
                            && is_smart_insert_space_diff(&obs_val, text)
                        {
                            let trailing = format!("{text} ");
                            let leading = format!(" {text}");
                            let both = format!(" {text} ");
                            let has_trailing = obs_val == trailing || obs_val == both;
                            let has_leading = obs_val == leading || obs_val == both;
                            if has_trailing {
                                let _ = self.backend.press_key("backspace", 1).await;
                            }
                            if has_leading {
                                let char_len = text.chars().count();
                                if char_len > 0 {
                                    let _ = self.backend.press_key("left", char_len).await;
                                }
                                let _ = self.backend.press_key("backspace", 1).await;
                                if char_len > 0 {
                                    let _ = self.backend.press_key("right", char_len).await;
                                }
                            }
                            let reread_deadline = Instant::now() + Duration::from_millis(800);
                            let reread_val = self
                                .read_post_fill_ax(reread_deadline, pre_seq, need_full)
                                .await
                                .and_then(|scr| {
                                    resolve_post_fill_value(
                                        &scr,
                                        &pre_meta,
                                        parsed_sel.as_ref(),
                                        text,
                                    )
                                });
                            after_val_raw = match reread_val {
                                Some(v) if v != obs_val => Some(v),
                                _ => Some(strip_ios_smart_insert_space(&obs_val, text)),
                            };
                            extra.insert("trimmed_smart_insert_space".into(), Value::Bool(true));
                        }

                        let mut warnings: Vec<InputWarning> = Vec::new();
                        let (value_changed, eval_warn) = if readback_failed {
                            (
                                None,
                                Some(InputWarning::new(
                                    InputWarningCode::ReadbackUnavailable,
                                    "post-input AX readback timed out or failed",
                                    Some("observe screen before retrying or submitting".to_owned()),
                                )),
                            )
                        } else {
                            evaluate_value_change(
                                pre_meta.value_before.as_deref(),
                                after_val_raw.as_deref(),
                                text,
                                pre_meta.is_secure,
                            )
                        };
                        if let Some(w) = eval_warn {
                            warnings.push(w);
                        }
                        let has_blocking = warnings.iter().any(InputWarning::blocks_submit);
                        let mut input_outcome = if has_blocking {
                            InputOutcome::Unverified
                        } else {
                            InputOutcome::Confirmed
                        };

                        let submit_sent = if verify_before_submit {
                            if has_blocking {
                                warnings.push(InputWarning::new(
                                    InputWarningCode::SubmitDeferredOnWarning,
                                    "Return/submit deferred because input verification reported a warning",
                                    None,
                                ));
                                Some(false)
                            } else {
                                match self.backend.press_key("enter", 1).await {
                                    Ok(()) => Some(true),
                                    Err(_) => {
                                        input_outcome = InputOutcome::Unknown;
                                        None
                                    }
                                }
                            }
                        } else {
                            Some(req.submit)
                        };

                        extra.insert(
                            "value_before".into(),
                            if pre_meta.is_secure {
                                Value::Null
                            } else {
                                serde_json::json!(pre_meta.value_before)
                            },
                        );
                        extra.insert(
                            "value".into(),
                            if pre_meta.is_secure {
                                Value::Null
                            } else {
                                serde_json::json!(after_val_raw)
                            },
                        );
                        extra.insert("value_changed".into(), serde_json::json!(value_changed));
                        extra.insert("screen_changed".into(), serde_json::json!(screen_changed));
                        extra.insert("submit_sent".into(), serde_json::json!(submit_sent));
                        extra.insert("input_outcome".into(), serde_json::json!(input_outcome));
                        if !warnings.is_empty() {
                            extra.insert("warnings".into(), serde_json::json!(warnings));
                        }
                    }
                }
                "tap" | "double_tap" | "long_press" => {
                    let tap_hold = if action == "tap" {
                        Some(resolve_tap_hold_secs(req.hold)?)
                    } else {
                        None
                    };
                    let (hx, hy, resolved_lbl, scrolled) =
                        self.resolve_required_target_with_meta(req).await?;
                    self.policy
                        .check_target_label_risk(resolved_lbl.as_deref(), effective_confirm_risky)
                        .map_err(|e| {
                            self.issue_approval_card_for_error(
                                &session_id,
                                &udid,
                                &lease_id,
                                action,
                                &approval_args,
                                require_human,
                                e,
                            )
                        })?;
                    if req.banner_guard && f64::from(hy) / 65535.0 < 0.25 {
                        self.maybe_dismiss_banner(req.banner_wait_timeout.unwrap_or(1.5))
                            .await?;
                    }
                    match action {
                        "tap" => {
                            let hold_secs = tap_hold.unwrap_or(DEFAULT_TAP_HOLD_SECS);
                            self.backend.tap_with_hold(hx, hy, hold_secs).await?;
                            extra.insert("hold".into(), serde_json::json!(hold_secs));
                        }
                        "double_tap" => self.backend.double_tap(hx, hy).await?,
                        "long_press" => {
                            self.backend
                                .long_press(hx, hy, req.hold.unwrap_or(0.8))
                                .await?
                        }
                        _ => unreachable!(),
                    }
                    if scrolled {
                        extra.insert("auto_scrolled_for_bottom_chrome".into(), Value::Bool(true));
                    }
                    extra.insert("hid".into(), serde_json::json!([hx, hy]));
                }
                "swipe" | "drag" | "scroll" => {
                    let (x1, y1, x2, y2) = if action == "scroll" {
                        self.resolve_scroll_coords(req).await?
                    } else {
                        self.resolve_swipe_coords(req).await?
                    };
                    let dur = req.duration.unwrap_or(0.35);
                    let steps = req.steps.unwrap_or(24);
                    if let Some(until_val) = req.until.as_ref().filter(|_| action == "scroll") {
                        let sel = parse_selector_value(until_val)?;
                        let max_s = req.max_steps.unwrap_or(10);
                        let mut found = false;
                        let mut steps_taken = 0usize;
                        let mut stopped_reason = "max_steps";
                        let mut prev_anchors: Option<Vec<(String, i32, i32)>> = None;
                        let mut stagnant_steps = 0usize;
                        for _ in 0..max_s {
                            let screen = match self
                                .read_ax_normalized(None, sel.needs_identifier(), false, false)
                                .await
                            {
                                Ok((_, scr)) => scr,
                                Err(err) if is_ax_unavailable_error(&err) => {
                                    let fallback_mode = if sel.role.is_none() { "ocr" } else { "vision" };
                                    let obs = Box::pin(self.observe(&ObserveOptions {
                                        elements_mode: Some(fallback_mode.to_string()),
                                        include_image: false,
                                        skip_icon_detector: sel.role.is_none(),
                                        ..ObserveOptions::default()
                                    }))
                                    .await?;
                                    vision_elements_to_ax_screen(&obs.elements, &obs.geometry)
                                }
                                Err(err) => return Err(err),
                            };
                            if !sel.find_in_screen(&screen).is_empty() {
                                found = true;
                                stopped_reason = "found";
                                break;
                            }
                            let curr_anchors = scroll_anchor_snapshot(&screen);
                            if let Some(ref prev) = prev_anchors {
                                if !scroll_did_progress(prev, &curr_anchors) {
                                    stagnant_steps += 1;
                                    if stagnant_steps >= 2 {
                                        stopped_reason = "at_edge";
                                        break;
                                    }
                                } else {
                                    stagnant_steps = 0;
                                }
                            }
                            prev_anchors = Some(curr_anchors);
                            self.backend.drag(x1, y1, x2, y2, dur, steps).await?;
                            steps_taken += 1;
                            tokio::time::sleep(Duration::from_millis(250)).await;
                        }
                        extra.insert("until_found".into(), Value::Bool(found));
                        extra.insert("steps_taken".into(), Value::from(steps_taken));
                        extra.insert("stopped_reason".into(), Value::String(stopped_reason.into()));
                    } else {
                        self.backend.drag(x1, y1, x2, y2, dur, steps).await?;
                    }
                    extra.insert("hid_from".into(), serde_json::json!([x1, y1]));
                    extra.insert("hid_to".into(), serde_json::json!([x2, y2]));
                }
                "stroke" => {
                    let raw_pts = req.points.as_deref().ok_or_else(|| {
                        CoreError::coded(
                            "INVALID_PARAMS",
                            "stroke requires 'points' with at least 2 waypoints",
                        )
                    })?;
                    if raw_pts.len() < 2 || raw_pts.len() > 4096 {
                        return Err(CoreError::coded(
                            "INVALID_PARAMS",
                            format!(
                                "stroke requires between 2 and 4096 waypoints, got {}",
                                raw_pts.len()
                            ),
                        ));
                    }
                    let space =
                        CoordinateSpace::parse(req.coord_space.as_deref().unwrap_or("pixel"))?;
                    let geom = if matches!(space, CoordinateSpace::Hid) {
                        None
                    } else {
                        Some(self.ensure_geometry().await?)
                    };
                    let mut hid_pts = Vec::with_capacity(raw_pts.len());
                    for pt in raw_pts {
                        let (x, y) = pt.xy();
                        if !x.is_finite() || !y.is_finite() {
                            return Err(CoreError::coded(
                                "INVALID_PARAMS",
                                "stroke waypoint coordinates must be finite numbers",
                            ));
                        }
                        hid_pts.push(to_oriented_hid_point(x, y, space, geom.as_ref())?);
                    }
                    let dur = req.duration.unwrap_or(0.45);
                    self.backend.stroke(&hid_pts, dur, req.steps).await?;
                    let first = hid_pts[0];
                    let last = *hid_pts.last().unwrap();
                    extra.insert("point_count".into(), Value::from(hid_pts.len()));
                    extra.insert("duration".into(), serde_json::json!(dur));
                    extra.insert("hid_from".into(), serde_json::json!([first.0, first.1]));
                    extra.insert("hid_to".into(), serde_json::json!([last.0, last.1]));
                }
                "strokes" => {
                    let raw_strokes = req.strokes.as_deref().ok_or_else(|| {
                        CoreError::coded(
                            "INVALID_PARAMS",
                            "strokes requires 'strokes' with between 1 and 1024 entries",
                        )
                    })?;
                    if raw_strokes.is_empty() || raw_strokes.len() > 1024 {
                        return Err(CoreError::coded(
                            "INVALID_PARAMS",
                            format!(
                                "strokes requires between 1 and 1024 entries, got {}",
                                raw_strokes.len()
                            ),
                        ));
                    }
                    let space =
                        CoordinateSpace::parse(req.coord_space.as_deref().unwrap_or("pixel"))?;
                    let geom = if matches!(space, CoordinateSpace::Hid) {
                        None
                    } else {
                        Some(self.ensure_geometry().await?)
                    };
                    let default_dur = req.duration.unwrap_or(0.30);
                    let mut segments = Vec::with_capacity(raw_strokes.len());
                    let mut total_pts = 0usize;
                    let mut tap_count = 0usize;
                    let mut dot_count = 0usize;
                    for (idx, spec) in raw_strokes.iter().enumerate() {
                        match spec {
                            StrokeSpec::Tap {
                                tap,
                                hold_ms,
                                after_ms,
                            } => {
                                let (x, y) = tap.xy();
                                if !x.is_finite() || !y.is_finite() {
                                    return Err(CoreError::coded(
                                        "INVALID_PARAMS",
                                        format!("strokes[{idx}].tap coordinates must be finite numbers"),
                                    ));
                                }
                                let (hx, hy) =
                                    to_oriented_hid_point(x, y, space, geom.as_ref())?;
                                let hold_secs = (hold_ms.unwrap_or(40).clamp(20, 2000) as f64)
                                    / 1000.0;
                                total_pts += 1;
                                tap_count += 1;
                                segments.push(agent_iphone_protocol::StrokeSegment::tap(
                                    hx,
                                    hy,
                                    hold_secs,
                                    after_ms.map(|ms| ms.min(5000)),
                                ));
                            }
                            StrokeSpec::Sleep { sleep_ms } => {
                                segments.push(agent_iphone_protocol::StrokeSegment::sleep_ms(
                                    (*sleep_ms).min(5000),
                                ));
                            }
                            StrokeSpec::Dot {
                                dot,
                                radius,
                                duration,
                                after_ms,
                            } => {
                                let (cx, cy) = dot.xy();
                                if !cx.is_finite() || !cy.is_finite() {
                                    return Err(CoreError::coded(
                                        "INVALID_PARAMS",
                                        format!("strokes[{idx}].dot coordinates must be finite numbers"),
                                    ));
                                }
                                let r = if matches!(space, CoordinateSpace::Hid) {
                                    radius.unwrap_or(140.0).clamp(20.0, 1500.0)
                                } else {
                                    radius.unwrap_or(4.5).clamp(1.0, 40.0)
                                };
                                // Closed concentric spiral (outer ring -> inner ring -> center -> outer start)
                                // so `first == last` triggers active contact-latch + seam seal and renders
                                // a 100% solid filled dot rather than a hollow ring on PencilKit.
                                let mut raw_dot_pts = Vec::with_capacity(19);
                                for i in 0..=10 {
                                    let a = (i as f64 / 10.0) * std::f64::consts::TAU;
                                    raw_dot_pts.push((cx + r * a.cos(), cy + r * a.sin()));
                                }
                                let r_inner = r * 0.45;
                                for i in 0..=6 {
                                    let a = (i as f64 / 6.0) * std::f64::consts::TAU;
                                    raw_dot_pts
                                        .push((cx + r_inner * a.cos(), cy + r_inner * a.sin()));
                                }
                                raw_dot_pts.push((cx, cy));
                                raw_dot_pts.push((cx + r, cy));

                                let mut hid_pts = Vec::with_capacity(raw_dot_pts.len());
                                for (px, py) in raw_dot_pts {
                                    hid_pts.push(to_oriented_hid_point(
                                        px,
                                        py,
                                        space,
                                        geom.as_ref(),
                                    )?);
                                }
                                total_pts += hid_pts.len();
                                dot_count += 1;
                                segments.push(agent_iphone_protocol::StrokeSegment {
                                    points: hid_pts,
                                    duration_secs: duration.unwrap_or(0.14),
                                    samples: None,
                                    after_ms: after_ms.map(|ms| ms.min(5000)),
                                });
                            }
                            StrokeSpec::Points(pts) => {
                                if pts.len() < 2 || pts.len() > 4096 {
                                    return Err(CoreError::coded(
                                        "INVALID_PARAMS",
                                        format!(
                                            "strokes[{idx}] requires between 2 and 4096 waypoints, got {}",
                                            pts.len()
                                        ),
                                    ));
                                }
                                let mut hid_pts = Vec::with_capacity(pts.len());
                                for pt in pts {
                                    let (x, y) = pt.xy();
                                    if !x.is_finite() || !y.is_finite() {
                                        return Err(CoreError::coded(
                                            "INVALID_PARAMS",
                                            "strokes waypoint coordinates must be finite numbers",
                                        ));
                                    }
                                    hid_pts.push(to_oriented_hid_point(
                                        x,
                                        y,
                                        space,
                                        geom.as_ref(),
                                    )?);
                                }
                                total_pts += hid_pts.len();
                                segments.push(agent_iphone_protocol::StrokeSegment {
                                    points: hid_pts,
                                    duration_secs: default_dur,
                                    samples: req.steps,
                                    after_ms: None,
                                });
                            }
                            StrokeSpec::Detailed {
                                points,
                                duration,
                                steps,
                                after_ms,
                            } => {
                                if points.len() < 2 || points.len() > 4096 {
                                    return Err(CoreError::coded(
                                        "INVALID_PARAMS",
                                        format!(
                                            "strokes[{idx}] requires between 2 and 4096 waypoints, got {}",
                                            points.len()
                                        ),
                                    ));
                                }
                                let mut hid_pts = Vec::with_capacity(points.len());
                                for pt in points {
                                    let (x, y) = pt.xy();
                                    if !x.is_finite() || !y.is_finite() {
                                        return Err(CoreError::coded(
                                            "INVALID_PARAMS",
                                            "strokes waypoint coordinates must be finite numbers",
                                        ));
                                    }
                                    hid_pts.push(to_oriented_hid_point(
                                        x,
                                        y,
                                        space,
                                        geom.as_ref(),
                                    )?);
                                }
                                total_pts += hid_pts.len();
                                segments.push(agent_iphone_protocol::StrokeSegment {
                                    points: hid_pts,
                                    duration_secs: duration.unwrap_or(default_dur),
                                    samples: (*steps).or(req.steps),
                                    after_ms: after_ms.map(|ms| ms.min(5000)),
                                });
                            }
                        }
                    }
                    let gap_ms = req.gap_ms.unwrap_or(18);
                    let total_frames =
                        agent_iphone_protocol::estimate_stroke_batch_frames(&segments);
                    let count = self.backend.strokes(&segments, gap_ms).await?;
                    extra.insert("stroke_count".into(), Value::from(count));
                    extra.insert("tap_count".into(), Value::from(tap_count));
                    extra.insert("dot_count".into(), Value::from(dot_count));
                    extra.insert("total_points".into(), Value::from(total_pts));
                    extra.insert("total_frames".into(), Value::from(total_frames));
                    extra.insert("gap_ms".into(), Value::from(gap_ms));
                }
                "svg_path" => {
                    let d = req
                        .svg_path
                        .as_deref()
                        .or(req.text.as_deref())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| {
                            CoreError::coded(
                                "INVALID_PARAMS",
                                "svg_path requires a non-empty 'svg_path' (or 'text') SVG d string",
                            )
                        })?;
                    let fit_box = match (req.x, req.y, req.width, req.height) {
                        (Some(x), Some(y), Some(w), Some(h)) => Some((x, y, w, h)),
                        _ => None,
                    };
                    let transform = agent_iphone_protocol::SvgPathTransform {
                        scale: req.scale,
                        offset_x: if fit_box.is_some() {
                            0.0
                        } else {
                            req.x.unwrap_or(0.0)
                        },
                        offset_y: if fit_box.is_some() {
                            0.0
                        } else {
                            req.y.unwrap_or(0.0)
                        },
                        fit_box,
                        curve_steps: req.steps.map(|s| s.clamp(4, 64)),
                    };
                    let polylines = agent_iphone_protocol::flatten_svg_path(d, transform)
                        .map_err(|e| CoreError::coded("INVALID_PARAMS", e.to_string()))?;
                    if polylines.len() > 512 {
                        return Err(CoreError::coded(
                            "INVALID_PARAMS",
                            format!("svg_path produced {} subpaths (max 512)", polylines.len()),
                        ));
                    }
                    let space =
                        CoordinateSpace::parse(req.coord_space.as_deref().unwrap_or("pixel"))?;
                    let geom = if matches!(space, CoordinateSpace::Hid) {
                        None
                    } else {
                        Some(self.ensure_geometry().await?)
                    };
                    let sub_lens: Vec<f64> = polylines
                        .iter()
                        .map(|path| {
                            path.windows(2)
                                .map(|w| {
                                    let dx = w[1].0 - w[0].0;
                                    let dy = w[1].1 - w[0].1;
                                    (dx * dx + dy * dy).sqrt()
                                })
                                .sum::<f64>()
                                .max(1.0)
                        })
                        .collect();
                    let total_len: f64 = sub_lens.iter().sum::<f64>().max(1.0);
                    let total_dur = req
                        .duration
                        .unwrap_or_else(|| (polylines.len() as f64 * 0.30).clamp(0.25, 25.0));
                    let mut segments = Vec::with_capacity(polylines.len());
                    let mut total_pts = 0usize;
                    for (path, len) in polylines.iter().zip(sub_lens.iter()) {
                        let mut hid_pts = Vec::with_capacity(path.len());
                        for &(px, py) in path {
                            hid_pts.push(to_oriented_hid_point(px, py, space, geom.as_ref())?);
                        }
                        let seg_dur = (total_dur * (len / total_len)).clamp(0.04, 10.0);
                        total_pts += hid_pts.len();
                        segments.push(agent_iphone_protocol::StrokeSegment {
                            points: hid_pts,
                            duration_secs: seg_dur,
                            samples: None,
                            after_ms: None,
                        });
                    }
                    let gap_ms = req.gap_ms.unwrap_or(18);
                    let total_frames =
                        agent_iphone_protocol::estimate_stroke_batch_frames(&segments);
                    let count = self.backend.strokes(&segments, gap_ms).await?;
                    extra.insert("stroke_count".into(), Value::from(count));
                    extra.insert("total_points".into(), Value::from(total_pts));
                    extra.insert("total_frames".into(), Value::from(total_frames));
                    extra.insert("gap_ms".into(), Value::from(gap_ms));
                }
                "pinch" => {
                    let (cx, cy) = match self.resolve_optional_target(req).await? {
                        Some((hx, hy, _)) => (hx, hy),
                        None => (32768, 32768),
                    };
                    self.backend
                        .pinch(
                            cx,
                            cy,
                            req.scale.unwrap_or(1.5),
                            req.rotate_deg.unwrap_or(0.0),
                            req.duration.unwrap_or(0.4),
                            req.steps.unwrap_or(20),
                        )
                        .await?;
                }
                "ax_press" => {
                    let hold_secs = resolve_tap_hold_secs(req.hold)?;
                    let targets = parse_ax_press_targets(req)?;
                    let mut pressed = Vec::new();
                    let mut last_hid: Option<[u16; 2]> = None;
                    let mut any_scrolled = false;
                    let mut any_hid_gate_refreshed = false;
                    let mut verified_all = true;
                    let mut last_screen_changed: Option<bool> = None;
                    let mut no_effect_target: Option<String> = None;

                    for (display_label, sel) in targets {
                        self.policy
                            .check_target_label_risk(Some(&display_label), effective_confirm_risky)
                            .map_err(|e| {
                                self.issue_approval_card_for_error(
                                    &session_id,
                                    &udid,
                                    &lease_id,
                                    action,
                                    &approval_args,
                                    require_human,
                                    e,
                                )
                            })?;
                        let need_full = sel.needs_identifier();
                        let (el, _pre_seq, pre_screen, scrolled) = self
                            .resolve_ax_element_safely(&sel, None, need_full)
                            .await?;
                        if scrolled {
                            any_scrolled = true;
                        }
                        self.policy
                            .check_target_label_risk(el.label.as_deref(), effective_confirm_risky)
                            .map_err(|e| {
                                self.issue_approval_card_for_error(
                                    &session_id,
                                    &udid,
                                    &lease_id,
                                    action,
                                    &approval_args,
                                    require_human,
                                    e,
                                )
                            })?;
                        let _frame = el.frame.ok_or_else(|| {
                            CoreError::coded(
                                "NO_FRAME",
                                format!("element {display_label:?} has no frame"),
                            )
                        })?;
                        let pre_sig = ax_screen_signature(&pre_screen);
                        let was_selected = el.selected;
                        let pre_snap =
                            PrePressTargetSnapshot::from_element(&el, &pre_screen, &display_label);
                        let (cx, cy) = select_safe_tap_point(&el, &pre_screen);
                        let geom = self.ensure_geometry().await?;
                        let (hx, hy) =
                            to_oriented_hid_point(cx, cy, CoordinateSpace::Point, Some(&geom))?;
                        self.backend.tap_with_hold(hx, hy, hold_secs).await?;
                        last_hid = Some([hx, hy]);
                        pressed.push(display_label.clone());
                        tokio::time::sleep(Duration::from_millis(140)).await;

                        // Verify press effect on non-mock backends so silent no-ops do not return
                        // false-positive `ok: true`. When unchanged, refresh the DisplayService
                        // HID auth gate + UniversalHID socket (self-healing streams dropped after
                        // Face ID / Camera / audio session interruptions) and retry once with a
                        // stronger dwell.
                        if !self.backend.is_mock() {
                            let mut changed = self
                                .check_ax_press_effect(&sel, &pre_sig, &pre_snap, need_full)
                                .await;
                            if changed == Some(false) && !was_selected {
                                let _ = self.backend.sleep_hid_and_display().await;
                                any_hid_gate_refreshed = true;
                                let retry_hold = hold_secs.max(0.14);
                                self.backend.tap_with_hold(hx, hy, retry_hold).await?;
                                tokio::time::sleep(Duration::from_millis(160)).await;
                                changed = self
                                    .check_ax_press_effect(&sel, &pre_sig, &pre_snap, need_full)
                                    .await;
                            }
                            last_screen_changed = changed;
                            match changed {
                                Some(false) if !was_selected => {
                                    verified_all = false;
                                    no_effect_target = Some(display_label);
                                    break;
                                }
                                None => {
                                    verified_all = false;
                                }
                                _ => {}
                            }
                        }
                    }

                    extra.insert("pressed".into(), serde_json::json!(pressed));
                    extra.insert("hold".into(), serde_json::json!(hold_secs));
                    extra.insert("verified".into(), Value::Bool(verified_all));
                    if let Some(sc) = last_screen_changed {
                        extra.insert("screen_changed".into(), Value::Bool(sc));
                    }
                    if let Some(hid) = last_hid {
                        extra.insert("hid".into(), serde_json::json!(hid));
                    }
                    if any_scrolled {
                        extra.insert("auto_scrolled_for_bottom_chrome".into(), Value::Bool(true));
                    }
                    if any_hid_gate_refreshed {
                        extra.insert("hid_gate_refreshed".into(), Value::Bool(true));
                    }
                    if let Some(target_desc) = no_effect_target {
                        extra.insert("ok".into(), Value::Bool(false));
                        extra.insert("error".into(), Value::String("AX_PRESS_NO_EFFECT".into()));
                        extra.insert(
                            "message".into(),
                            Value::String(format!(
                                "ax_press tapped {target_desc:?} (with HID gate refresh & retry) but accessibility state did not change."
                            )),
                        );
                        extra.insert(
                            "hint".into(),
                            Value::String(
                                "Verify the element is interactive/unobstructed or retry with `tap` + explicit `hold`."
                                    .into(),
                            ),
                        );
                    }
                }
                "slider" => {
                    let target_ratio = req
                        .target_ratio
                        .or_else(|| req.text.as_deref().and_then(parse_ax_slider_ratio))
                        .ok_or_else(|| {
                            CoreError::coded(
                                "INVALID_PARAMS",
                                "slider requires `target_ratio` in 0.0..=1.0 (or `text` such as \"75%\")",
                            )
                        })?;
                    let slider_sel = if let Some(ref sv) = req.selector {
                        parse_selector_value(sv)?
                    } else if let Some(ref lbl) = req.label {
                        parse_selector(lbl)?
                    } else if let Some(ref id) = req.identifier {
                        Selector {
                            id: Some(TextMatch::exact(id)),
                            ..Default::default()
                        }
                    } else {
                        Selector {
                            role: Some("slider".into()),
                            ..Default::default()
                        }
                    };
                    let need_full = slider_sel.needs_identifier() || req.identifier.is_some();
                    let (el, _seq, pre_scr, scrolled) = self
                        .resolve_ax_element_safely(&slider_sel, None, need_full)
                        .await?;
                    self.policy
                        .check_target_label_risk(el.label.as_deref(), effective_confirm_risky)
                        .map_err(|e| {
                            self.issue_approval_card_for_error(
                                &session_id,
                                &udid,
                                &lease_id,
                                action,
                                &approval_args,
                                require_human,
                                e,
                            )
                        })?;
                    let track_frame = el.frame.ok_or_else(|| {
                        CoreError::coded("NO_FRAME", "matched slider AX element has no frame")
                    })?;
                    let anchor = RowAnchorRef::from_element(&pre_scr, &el);
                    let initial_ratio = el
                        .value
                        .as_deref()
                        .and_then(parse_ax_slider_ratio)
                        .unwrap_or(0.5);
                    let orientation = match req
                        .direction
                        .as_deref()
                        .unwrap_or("")
                        .trim()
                        .to_ascii_lowercase()
                        .as_str()
                    {
                        "vertical" | "vertical_bottom_to_top" | "up" => {
                            SliderOrientation::VerticalBottomToTop
                        }
                        "vertical_top_to_bottom" | "down" => SliderOrientation::VerticalTopToBottom,
                        "horizontal" => SliderOrientation::Horizontal,
                        _ if track_frame.h > track_frame.w * 1.5 => {
                            SliderOrientation::VerticalBottomToTop
                        }
                        _ => SliderOrientation::Horizontal,
                    };
                    let mut slider_cfg = SliderConfig {
                        orientation,
                        ..SliderConfig::default()
                    };
                    if let Some(ms) = req.max_steps.filter(|&m| m >= 1) {
                        slider_cfg.max_iterations = ms;
                    }
                    let mut ctrl = SliderController::new(target_ratio, initial_ratio, slider_cfg)?
                        .with_track_frame(track_frame);
                    let geom = self.ensure_geometry().await?;
                    let step_dur = req.duration.unwrap_or(0.18).clamp(0.05, 5.0);
                    let step_pts = req.steps.unwrap_or(14).max(2);

                    let mut observed_ratio = initial_ratio;
                    let final_step: SliderStepAction;
                    loop {
                        let next = ctrl.step(observed_ratio)?;
                        match next {
                            SliderStepAction::DragTo {
                                commanded_ratio,
                                screen_point,
                                ..
                            } => {
                                let from_pt = ctrl
                                    .ratio_to_point(observed_ratio)
                                    .unwrap_or_else(|| track_frame.center());
                                let to_pt =
                                    screen_point.unwrap_or_else(|| track_frame.center());
                                let (hx1, hy1) = to_oriented_hid_point(
                                    from_pt.0,
                                    from_pt.1,
                                    CoordinateSpace::Point,
                                    Some(&geom),
                                )?;
                                let (hx2, hy2) = to_oriented_hid_point(
                                    to_pt.0,
                                    to_pt.1,
                                    CoordinateSpace::Point,
                                    Some(&geom),
                                )?;
                                self.backend
                                    .drag(hx1, hy1, hx2, hy2, step_dur, step_pts)
                                    .await?;
                                tokio::time::sleep(Duration::from_millis(90)).await;
                                if let Ok((_, fresh_scr)) = self
                                    .backend
                                    .read_ax(Some(Duration::ZERO), need_full, false, false)
                                    .await
                                {
                                    let fresh_el = resolve_row_anchor(&fresh_scr, &anchor)
                                        .or_else(|| fresh_scr.by_id(&el.id))
                                        .or_else(|| {
                                            slider_sel.find_in_screen(&fresh_scr).into_iter().next()
                                        });
                                    if let Some(fe) = fresh_el {
                                        if let Some(f) = fe.frame {
                                            ctrl = ctrl.with_track_frame(f);
                                        }
                                        if let Some(r) =
                                            fe.value.as_deref().and_then(parse_ax_slider_ratio)
                                        {
                                            if self.backend.is_mock()
                                                && (r - observed_ratio).abs() < 1e-6
                                            {
                                                observed_ratio = commanded_ratio;
                                            } else {
                                                observed_ratio = r;
                                            }
                                            continue;
                                        }
                                    }
                                }
                                if self.backend.is_mock() {
                                    observed_ratio = commanded_ratio;
                                }
                            }
                            terminal => {
                                final_step = terminal;
                                break;
                            }
                        }
                    }

                    let converged = matches!(final_step, SliderStepAction::Converged { .. });
                    if scrolled {
                        extra.insert("auto_scrolled_for_bottom_chrome".into(), Value::Bool(true));
                    }
                    extra.insert("target_ratio".into(), serde_json::json!(target_ratio));
                    extra.insert("initial_ratio".into(), serde_json::json!(initial_ratio));
                    extra.insert("final_ratio".into(), serde_json::json!(observed_ratio));
                    extra.insert("iterations".into(), serde_json::json!(ctrl.iteration));
                    extra.insert(
                        "overshoot_count".into(),
                        serde_json::json!(ctrl.overshoot_count),
                    );
                    extra.insert("converged".into(), Value::Bool(converged));
                    extra.insert("slider_outcome".into(), serde_json::to_value(final_step)?);
                }
                "webview_eval" => {
                    if require_human && !human_approved {
                        let base_err = CoreError::coded(
                            "APPROVAL_REQUIRED",
                            "webview_eval requires out-of-band human operator approval (--require-human-approval).",
                        );
                        return Err(self.issue_approval_card_for_error(
                            &session_id,
                            &udid,
                            &lease_id,
                            action,
                            &approval_args,
                            require_human,
                            base_err,
                        ));
                    }
                    let expr = req.text.as_deref().unwrap_or("").trim();
                    let (app_id_opt, page_id_opt) = parse_webview_target_ident(req.identifier.as_deref());
                    self.validate_webview_target(app_id_opt.as_deref()).await?;
                    let await_promise = !req.exact;
                    let eval_res = self
                        .backend
                        .webview_eval(app_id_opt.as_deref(), page_id_opt, expr, await_promise)
                        .await?;
                    extra.insert("webview_eval".into(), serde_json::to_value(eval_res)?);
                }
                "clipboard_set" => {
                    if let Some(img_path_str) = req
                        .image_path
                        .as_deref()
                        .or(req.local_path.as_deref())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        let path = Path::new(img_path_str);
                        let bytes = std::fs::read(path).map_err(|e| {
                            CoreError::coded(
                                "FILE_NOT_FOUND",
                                format!("Failed to read clipboard image {}: {e}", path.display()),
                            )
                        })?;
                        let uti = detect_clipboard_image_uti(path, &bytes)?;
                        let receipt = self.backend.set_clipboard_image(&bytes, uti).await?;
                        extra.insert("clipboard".into(), receipt);
                        extra.insert("kind".into(), Value::String("image".into()));
                        extra.insert("image_path".into(), Value::String(img_path_str.to_string()));
                    } else if let Some(text) = req.text.as_deref() {
                        let receipt = self.backend.set_clipboard_text(text).await?;
                        extra.insert("clipboard".into(), receipt);
                        extra.insert("kind".into(), Value::String("text".into()));
                    } else {
                        return Err(CoreError::coded(
                            "INVALID_PARAMS",
                            "clipboard_set requires either `text` or `image_path`.",
                        ));
                    }
                }
                "handle_alert" => {
                    let (_, screen) = self
                        .read_ax_normalized(Some(Duration::ZERO), false, false, false)
                        .await?;
                    let Some(alert) = detect_active_alert(&screen) else {
                        extra.insert("alert_found".into(), Value::Bool(false));
                        extra.insert("dismissed".into(), Value::Bool(false));
                        return Ok(());
                    };
                    let prefer = req
                        .prefer
                        .as_deref()
                        .unwrap_or("cancel")
                        .trim()
                        .to_ascii_lowercase();
                    let chosen = if let Some(wanted_label) = req
                        .label
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        let wanted_lc = wanted_label.to_ascii_lowercase();
                        alert
                            .buttons
                            .iter()
                            .find(|b| b.label.trim().to_ascii_lowercase() == wanted_lc)
                            .or_else(|| {
                                alert
                                    .buttons
                                    .iter()
                                    .find(|b| b.label.to_ascii_lowercase().contains(&wanted_lc))
                            })
                            .cloned()
                            .ok_or_else(|| {
                                CoreError::with_details(
                                    "ALERT_BUTTON_NOT_FOUND",
                                    format!(
                                        "Alert button matching {wanted_label:?} was not found in active alert."
                                    ),
                                    None,
                                    serde_json::json!({
                                        "active_alert": alert,
                                    }),
                                )
                            })?
                    } else {
                        let pick_kind = |target: AlertButtonKind| {
                            alert.buttons.iter().find(|b| b.kind == target).cloned()
                        };
                        let picked = match prefer.as_str() {
                            "accept" | "allow" | "ok" => pick_kind(AlertButtonKind::Accept)
                                .or_else(|| pick_kind(AlertButtonKind::Other)),
                            "destructive" => pick_kind(AlertButtonKind::Destructive),
                            _ => pick_kind(AlertButtonKind::Cancel)
                                .or_else(|| pick_kind(AlertButtonKind::Other))
                                .or_else(|| pick_kind(AlertButtonKind::Accept)),
                        };
                        picked.ok_or_else(|| {
                            CoreError::with_details(
                                "ALERT_BUTTON_NOT_FOUND",
                                format!(
                                    "No safe alert button matched prefer={prefer:?} (destructive buttons require explicit `label` + `confirm_risky: true`)."
                                ),
                                None,
                                serde_json::json!({ "active_alert": alert }),
                            )
                        })?
                    };
                    if chosen.kind == AlertButtonKind::Destructive && !effective_confirm_risky {
                        return Err(CoreError::with_details(
                            "RISKY_ACTION_BLOCKED",
                            format!(
                                "Alert button {:?} is destructive and requires confirm_risky=true.",
                                chosen.label
                            ),
                            Some("Pass --confirm-risky (or confirm_risky: true) to explicitly tap a destructive alert button.".into()),
                            serde_json::json!({
                                "button": chosen,
                                "active_alert": alert,
                            }),
                        ));
                    }
                    self.policy
                        .check_target_label_risk(Some(&chosen.label), effective_confirm_risky)?;
                    let geom = self.ensure_geometry().await?;
                    let (cx, cy) = chosen.center_pt.ok_or_else(|| {
                        CoreError::with_details(
                            "ALERT_BUTTON_NO_FRAME",
                            format!("Alert button {:?} has no on-screen coordinates.", chosen.label),
                            None,
                            serde_json::json!({ "button": chosen, "active_alert": alert }),
                        )
                    })?;
                    let (hx, hy) = to_oriented_hid_point(
                        cx,
                        cy,
                        CoordinateSpace::Point,
                        Some(&geom),
                    )?;
                    self.backend.tap(hx, hy).await?;
                    tokio::time::sleep(Duration::from_millis(250)).await;
                    let remaining_alert = match tokio::time::timeout(
                        Duration::from_millis(1500),
                        self.read_ax_normalized(Some(Duration::ZERO), false, false, false),
                    )
                    .await
                    {
                        Ok(Ok((_, after_screen))) => detect_active_alert(&after_screen),
                        _ => None,
                    };
                    extra.insert("alert_found".into(), Value::Bool(true));
                    extra.insert("dismissed".into(), Value::Bool(remaining_alert.is_none()));
                    extra.insert("is_system_alert".into(), Value::Bool(alert.is_system_alert));
                    extra.insert("banner_present".into(), Value::Bool(alert.banner_present));
                    if let Some(title) = alert.title {
                        extra.insert("alert_title".into(), Value::String(title));
                    }
                    extra.insert("tapped_button".into(), serde_json::to_value(&chosen)?);
                    if let Some(rem) = remaining_alert {
                        extra.insert("remaining_alert".into(), serde_json::to_value(rem)?);
                    }
                }
                "ax_action" => {
                    let ax_act = parse_ax_action_name(
                        req.ax_action
                            .as_deref()
                            .or(req.direction.as_deref())
                            .unwrap_or("activate"),
                    )?;
                    let (_, screen) = self
                        .read_ax_normalized(Some(Duration::from_millis(1500)), true, false, false)
                        .await?;
                    let target_el: AxElement = if let Some(ref sel_val) = req.selector {
                        let sel = parse_selector_value(sel_val)?;
                        resolve_one(&sel, &screen, true)?.clone()
                    } else if let Some(ref el_ref) = req.element_ref {
                        let clean_ref = el_ref.trim().trim_start_matches('@');
                        if let Some(found) = screen.elements.iter().find(|e| e.id == clean_ref) {
                            found.clone()
                        } else {
                            let sel = parse_selector_value(&serde_json::json!({ "label": clean_ref }))?;
                            resolve_one(&sel, &screen, true)?.clone()
                        }
                    } else {
                        let mut sel_map = Map::new();
                        if let Some(ref lbl) = req.label {
                            if req.exact {
                                sel_map.insert("label".into(), Value::String(lbl.clone()));
                            } else {
                                sel_map.insert("label_contains".into(), Value::String(lbl.clone()));
                            }
                        }
                        if let Some(ref id) = req.identifier {
                            sel_map.insert("id".into(), Value::String(id.clone()));
                        }
                        if let Some(ref role) = req.role {
                            sel_map.insert("role".into(), Value::String(role.clone()));
                        }
                        if sel_map.is_empty() {
                            return Err(CoreError::coded(
                                "INVALID_PARAMS",
                                "ax_action requires `selector`, `ref`, `label`, `identifier`, or `role`.",
                            ));
                        }
                        let sel = parse_selector_value(&Value::Object(sel_map))?;
                        resolve_one(&sel, &screen, true)?.clone()
                    };
                    self.policy
                        .check_target_label_risk(target_el.label.as_deref(), effective_confirm_risky)?;
                    let res = self
                        .backend
                        .ax_perform_action(
                            target_el.key,
                            Some(&target_el.id),
                            target_el.label.as_deref(),
                            ax_act,
                        )
                        .await?;
                    extra.insert("ax_action".into(), res);
                    extra.insert("target_id".into(), Value::String(target_el.id));
                    if let Some(lbl) = target_el.label {
                        extra.insert("target_label".into(), Value::String(lbl));
                    }
                }
                other => {
                    return Err(CoreError::coded(
                        "UNSUPPORTED_ACTION",
                        format!("Action {other:?} is not implemented"),
                    ));
                }
            }
            Ok(())
            }
            .await;

            if let Err(err) = dispatch_res {
                let effect = classify_error_effect(&err, true);
                let entry = self.journal.record(
                    action,
                    req.request_id.clone(),
                    effect,
                    err.to_string(),
                    Some(err.code().to_string()),
                    None,
                );
                if effect.is_unknown() {
                    self.taint.mark_tainted(
                        format!("{action} ended in unknown state: {err}"),
                        Some(entry.id),
                    );
                }
                return Err(err);
            }
            if is_hid_touch_or_key_action(action) {
                self.touch_hid_stream_activity().await;
            }
            let action_succeeded = extra.get("ok").and_then(Value::as_bool).unwrap_or(true);
            let keep_observation = req.reuse_observation && req.observation_id.is_none();
            if action_succeeded
                && !crate::policy::READ_ONLY_ACTIONS.contains(&action)
                && !keep_observation
            {
                self.invalidate_cached_observation().await;
            }
        }

        let observation = if req.observe_after {
            let delay = validated_observe_delay.unwrap_or_else(|| Duration::from_secs_f64(0.4));
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            let obs_opts = ObserveOptions {
                output_path: req.observe_output_path.clone(),
                elements_mode: req.observe_elements.clone(),
                max_dim: req.observe_max_dim,
                grid: req.grid,
                grid_step: req.grid_step,
                som: req.som,
                wait_stable: req.wait_stable,
                stable_timeout: req.stable_timeout,
                stable_settle: req.stable_settle,
                stable_poll_interval: req.stable_poll_interval,
                stable_threshold: req.stable_threshold,
                point_coords: req.point_coords,
                include_image: req.include_image.unwrap_or(true),
                image_format: req.image_format.clone(),
                image_quality: req.image_quality,
                session_key: req.session_key.clone(),
                ..Default::default()
            };
            Some(Box::pin(self.observe(&obs_opts)).await?)
        } else {
            None
        };

        let mut resp = Map::new();
        resp.insert("ok".into(), Value::Bool(true));
        resp.insert("action".into(), Value::String(action.to_string()));
        resp.insert("dry_run".into(), Value::Bool(decision.dry_run));
        for (k, v) in extra {
            resp.insert(k, v);
        }
        if let Some(obs) = observation {
            resp.insert("observation".into(), serde_json::to_value(obs)?);
        }
        let response_ok = resp.get("ok").and_then(Value::as_bool).unwrap_or(true);
        let response_err_code = resp
            .get("error")
            .and_then(Value::as_str)
            .map(ToString::to_string);
        let mut result = Value::Object(resp);
        self.steering.attach_to_response(&mut result);
        if response_ok {
            self.journal.record(
                action,
                req.request_id.clone(),
                ActionEffect::Done,
                if decision.dry_run { "dry_run" } else { "ok" },
                None,
                None,
            );
            if let Some(scoped_rid) = scoped_request_id {
                self.policy.record_idempotent(scoped_rid, result.clone());
            }
        } else {
            let err_summary = response_err_code
                .as_deref()
                .unwrap_or("no_effect")
                .to_string();
            self.journal.record(
                action,
                req.request_id.clone(),
                ActionEffect::NotSent,
                err_summary,
                response_err_code,
                None,
            );
        }
        Ok(result)
    }

    /// Execute a batch of actions/sleeps/observes with `{{arg}}` template interpolation.
    #[allow(clippy::too_many_arguments)]
    pub async fn batch(
        &self,
        steps: &[Value],
        args: Option<&Map<String, Value>>,
        stop_on_error: bool,
        observe_after: bool,
        observe_elements: Option<String>,
        som: bool,
        point_coords: bool,
        include_image: bool,
        session_key: Option<String>,
    ) -> CoreResult<Value> {
        self.batch_with_options(
            steps,
            args,
            &BatchOptions {
                stop_on_error,
                observe_after,
                observe_elements,
                som,
                point_coords,
                include_image,
                list_elements_at_end: false,
                require_human_approval: false,
                session_key,
            },
        )
        .await
    }

    /// Execute a batch of actions/sleeps/observes with extended [`BatchOptions`]
    /// including `list_elements_at_end`.
    pub async fn batch_with_options(
        &self,
        steps: &[Value],
        args: Option<&Map<String, Value>>,
        opts: &BatchOptions,
    ) -> CoreResult<Value> {
        self.check_admitted_async(opts.session_key.as_deref())
            .await?;
        let (results, mut all_ok, _aborted_on_schema_error, _vars) =
            Box::pin(self.run_flow_steps(steps, args, opts, 0, Map::new(), 0)).await;

        let (final_obs, observe_after_error) = if opts.observe_after {
            match Box::pin(self.observe(&ObserveOptions {
                elements_mode: opts.observe_elements.clone(),
                som: opts.som,
                point_coords: opts.point_coords,
                include_image: opts.include_image,
                session_key: opts.session_key.clone(),
                ..Default::default()
            }))
            .await
            {
                Ok(obs) => (Some(obs), None),
                Err(err) => {
                    all_ok = false;
                    (None, Some(err.to_json_envelope()))
                }
            }
        } else {
            (None, None)
        };

        let elements_at_end = if opts.list_elements_at_end {
            match Box::pin(self.read(false, false, false, false, Some(1500))).await {
                Ok(val) => val.get("elements").cloned(),
                Err(_) => None,
            }
        } else {
            None
        };

        let mut payload = serde_json::json!({
            "ok": all_ok,
            "steps_executed": results.len(),
            "results": results,
            "observation": final_obs,
        });
        if let Some(obs_err) = observe_after_error {
            if let Some(obj) = payload.as_object_mut() {
                obj.insert("observe_after_error".into(), obs_err);
            }
        }
        if let Some(els) = elements_at_end {
            if let Some(obj) = payload.as_object_mut() {
                obj.insert("elements_at_end".into(), els);
            }
        }
        Ok(payload)
    }

    async fn invalidate_cached_observation(&self) {
        let mut st = self.state.lock().await;
        st.last_observation = None;
        st.last_row_anchors.clear();
        st.observation_generation = st.observation_generation.wrapping_add(1);
        st.observation_valid = false;
    }

    /// Run one level of batch steps, threading declarative flow variables through them.
    ///
    /// Recognised step kinds beyond a plain [`PhoneAction`] (`action` / `kind` field):
    /// - `sleep` — `seconds` / `duration` (default `0.5`, clamped to `0..=60`).
    /// - `observe` — an [`ObserveOptions`] payload.
    /// - `read_list` — AX snapshot as an ordered `@eN` list; optional `role`, `label`,
    ///   `exact`, `app_only`, `include_offscreen`, `full`, `limit`, `max_age_ms`, `store`.
    /// - `assert` — fail the step (`ASSERT_FAILED`) unless the condition holds, optionally
    ///   polling for `timeout` seconds.
    /// - `when` — evaluate a condition, then run `then` (or `else`) nested steps.
    ///
    /// Nested `when` branches are capped at [`FLOW_MAX_DEPTH`] levels.
    #[allow(clippy::too_many_arguments)]
    async fn run_flow_steps(
        &self,
        steps: &[Value],
        args: Option<&Map<String, Value>>,
        opts: &BatchOptions,
        start_index: usize,
        vars: Map<String, Value>,
        depth: u8,
    ) -> (Vec<Value>, bool, bool, Map<String, Value>) {
        let mut results = Vec::with_capacity(steps.len());
        let mut all_ok = true;
        let mut any_fatal_schema_error = false;
        let mut vars = vars;

        for (offset, raw_step) in steps.iter().enumerate() {
            let idx = start_index + offset;
            let step = match args {
                Some(a) => interpolate_templates(raw_step, a),
                None => raw_step.clone(),
            };
            let step = strip_null_fields(interpolate_flow_vars(&step, &vars));
            let kind = step
                .get("action")
                .or_else(|| step.get("kind"))
                .or_else(|| step.get("step"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();

            let mut nested_vars: Option<Map<String, Value>> = None;
            let mut fatal_schema_error = false;
            let outcome: CoreResult<Value> = match kind.as_str() {
                "sleep" => {
                    let secs = step
                        .get("seconds")
                        .or_else(|| step.get("duration"))
                        .and_then(Value::as_f64)
                        .filter(|v| v.is_finite())
                        .unwrap_or(0.5)
                        .clamp(0.0, 60.0);
                    tokio::time::sleep(Duration::from_secs_f64(secs)).await;
                    Ok(serde_json::json!({ "ok": true, "action": "sleep", "seconds": secs }))
                }
                "observe" => {
                    // Clear stale `read_list` AX `@eN` ref bindings and prior observation
                    // generation before attempting a refresh; if refresh fails, also clear
                    // cached observation/anchors so stale refs can NEVER drive a later mutation.
                    vars.remove("__ax_refs");
                    vars.remove("__ax_refs_scoped");
                    vars.remove("__obs_gen");
                    match serde_json::from_value::<ObserveOptions>(step.clone()) {
                        Ok(mut obs_opts) => {
                            obs_opts.session_key = opts.session_key.clone();
                            match Box::pin(self.observe(&obs_opts)).await {
                                Ok(o) => {
                                    let gen_id = self.state.lock().await.observation_generation;
                                    vars.insert("__obs_gen".to_string(), serde_json::json!(gen_id));
                                    vars.remove("__refs_invalidated");
                                    serde_json::to_value(o).map_err(CoreError::from)
                                }
                                Err(err) => {
                                    self.invalidate_cached_observation().await;
                                    vars.insert(
                                        "__refs_invalidated".to_string(),
                                        Value::Bool(true),
                                    );
                                    Err(err)
                                }
                            }
                        }
                        Err(e) => {
                            self.invalidate_cached_observation().await;
                            vars.insert("__refs_invalidated".to_string(), Value::Bool(true));
                            fatal_schema_error = true;
                            Err(CoreError::coded(
                                "INVALID_PARAMS",
                                format!("Invalid `observe` step options: {e}"),
                            ))
                        }
                    }
                }
                "read_list" | "list_elements" => {
                    // Clear prior `__ax_refs` BEFORE refresh so a failed `read_list` never
                    // leaves stale AX refs or cached observation anchors behind.
                    vars.remove("__ax_refs");
                    vars.remove("__ax_refs_scoped");
                    vars.remove("__obs_gen");
                    let outcome = Box::pin(self.flow_read_list(&step)).await;
                    match &outcome {
                        Ok(val) => {
                            vars.remove("__refs_invalidated");
                            vars.insert("__ax_refs_scoped".to_string(), Value::Bool(true));
                            if let Some(Value::Object(map)) = val.get("ref_map") {
                                vars.insert("__ax_refs".to_string(), Value::Object(map.clone()));
                            }
                            if let Some(name) = step.get("store").and_then(Value::as_str) {
                                let name = name.trim().to_string();
                                if !name.is_empty() {
                                    vars.insert(name, val.clone());
                                }
                            }
                        }
                        Err(_) => {
                            self.invalidate_cached_observation().await;
                            vars.insert("__refs_invalidated".to_string(), Value::Bool(true));
                        }
                    }
                    outcome.map(|mut val| {
                        if let Some(obj) = val.as_object_mut() {
                            obj.remove("ref_map");
                        }
                        val
                    })
                }
                "assert" => match Box::pin(self.flow_assert(&step)).await {
                    Ok(val) => Ok(val),
                    Err(err) => {
                        if err.code() == "INVALID_PARAMS" {
                            fatal_schema_error = true;
                        }
                        Err(err)
                    }
                },
                "when" => {
                    match Box::pin(self.flow_when(&step, args, opts, idx + 1, &vars, depth)).await {
                        Ok((val, updated, branch_fatal_schema)) => {
                            nested_vars = Some(updated);
                            if branch_fatal_schema {
                                fatal_schema_error = true;
                            }
                            Ok(val)
                        }
                        Err(err) => {
                            if err.code() == "INVALID_PARAMS" {
                                fatal_schema_error = true;
                            }
                            Err(err)
                        }
                    }
                }
                _ => {
                    let step_uses_ref = step
                        .as_object()
                        .is_some_and(|o| o.get("ref").is_some() || o.get("element_ref").is_some());
                    let refs_invalidated =
                        vars.get("__refs_invalidated") == Some(&Value::Bool(true));
                    if step_uses_ref && refs_invalidated {
                        Err(CoreError::coded(
                            "STALE_OBSERVATION",
                            "Cannot resolve element ref after a failed `observe` or `read_list` refresh; capture a fresh observation first.",
                        ))
                    } else {
                        let resolved_step = resolve_flow_ax_ref(step, &vars);
                        let still_uses_obs_ref = resolved_step.as_object().is_some_and(|o| {
                            o.get("ref").is_some() || o.get("element_ref").is_some()
                        });
                        let ax_refs_scoped =
                            vars.get("__ax_refs_scoped") == Some(&Value::Bool(true));
                        let obs_gen_stale = if still_uses_obs_ref
                            && let Some(expected_gen) =
                                vars.get("__obs_gen").and_then(Value::as_u64)
                        {
                            let st = self.state.lock().await;
                            !st.observation_valid || st.observation_generation != expected_gen
                        } else {
                            false
                        };
                        if still_uses_obs_ref && ax_refs_scoped {
                            Err(CoreError::coded(
                                "STALE_OBSERVATION",
                                "Element ref was not present in the latest `read_list` bindings; refusing to fall back to an older observation.",
                            ))
                        } else if obs_gen_stale {
                            Err(CoreError::coded(
                                "STALE_OBSERVATION",
                                "Flow observation generation was invalidated; capture a fresh observation before using `@eN` refs.",
                            ))
                        } else {
                            let parsed: CoreResult<PhoneAction> =
                                serde_json::from_value(resolved_step)
                                    .map_err(|e| CoreError::coded("INVALID_PARAMS", e.to_string()));
                            match parsed {
                                Ok(mut act) => {
                                    act.session_key = opts.session_key.clone();
                                    if opts.require_human_approval {
                                        act.require_human_approval = true;
                                    }
                                    Box::pin(self.act_inner(&act, true)).await
                                }
                                Err(err) => {
                                    // Always abort subsequent mutations when an action step fails
                                    // JSON/schema parsing, even under default `stop_on_error = false`.
                                    fatal_schema_error = true;
                                    Err(err)
                                }
                            }
                        }
                    }
                }
            };

            if let Some(updated) = nested_vars {
                vars = updated;
            }
            if fatal_schema_error {
                any_fatal_schema_error = true;
            }

            match outcome {
                Ok(val) => {
                    let failed = val.get("ok").and_then(Value::as_bool) == Some(false);
                    if failed {
                        all_ok = false;
                    }
                    results.push(serde_json::json!({ "step": idx, "result": val }));
                    if (failed && opts.stop_on_error) || fatal_schema_error {
                        break;
                    }
                }
                Err(err) => {
                    all_ok = false;
                    results
                        .push(serde_json::json!({ "step": idx, "error": err.to_json_envelope() }));
                    if opts.stop_on_error || fatal_schema_error {
                        break;
                    }
                }
            }
        }

        (results, all_ok, any_fatal_schema_error, vars)
    }

    /// `read_list` flow step: AX snapshot with stable `@eN` refs for declarative flows.
    async fn flow_read_list(&self, step: &Value) -> CoreResult<Value> {
        let app_only = step
            .get("app_only")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let include_offscreen = step
            .get("include_offscreen")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let full = step.get("full").and_then(Value::as_bool).unwrap_or(false);
        let exact = step.get("exact").and_then(Value::as_bool).unwrap_or(false);
        let limit = step
            .get("limit")
            .and_then(Value::as_u64)
            .map(|v| v as usize);
        let role = step.get("role").and_then(Value::as_str);
        let label = step.get("label").and_then(Value::as_str);
        let max_age_ms = step.get("max_age_ms").and_then(Value::as_u64);

        let raw = Box::pin(self.read(app_only, include_offscreen, full, false, max_age_ms)).await?;
        let elements = raw
            .get("elements")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();

        let mut list: Vec<Value> = Vec::new();
        for (index, el) in elements.iter().enumerate() {
            let el_role = el.get("role").and_then(Value::as_str).unwrap_or("");
            let el_label = el.get("label").and_then(Value::as_str);
            if let Some(want_role) = role {
                if !el_role.eq_ignore_ascii_case(want_role) {
                    continue;
                }
            }
            if let Some(needle) = label {
                if !text_matches(el_label.unwrap_or(""), needle, exact) {
                    continue;
                }
            }
            list.push(serde_json::json!({
                "ref": format!("@e{}", index + 1),
                "index": index,
                "role": el_role,
                "label": el_label,
                "value": el.get("value"),
                "identifier": el.get("identifier"),
                "frame": el.get("frame"),
                "enabled": el.get("enabled"),
                "focused": el.get("focused"),
                "on_screen": el.get("on_screen"),
            }));
        }
        if let Some(lim) = limit {
            list.truncate(lim);
        }

        let mut out = serde_json::json!({
            "ok": true,
            "action": "read_list",
            "seq": raw.get("seq"),
            "apps": raw.get("apps"),
            "element_count": list.len(),
            "tree_element_count": elements.len(),
            "elements": list,
            "ref_map": ax_ref_map(&elements),
        });
        if let Some(name) = step.get("store").and_then(Value::as_str) {
            out["stored_as"] = Value::String(name.trim().to_string());
        }
        Ok(out)
    }

    /// `assert` flow step: fail with `ASSERT_FAILED` unless the condition holds.
    async fn flow_assert(&self, step: &Value) -> CoreResult<Value> {
        let cond = FlowCondition::from_value(step)?;
        let timeout = parse_flow_optional_nonneg_f64(step, "timeout")?
            .unwrap_or(0.0)
            .clamp(0.0, 300.0);
        let _ = parse_flow_optional_nonneg_f64(step, "interval")?;
        let _ = parse_flow_optional_bool(step, "app_only")?;
        let _ = parse_flow_optional_bool(step, "include_offscreen")?;
        let started = Instant::now();
        let (matched, state) = Box::pin(self.eval_flow_condition(&cond, timeout, step)).await?;
        if matched {
            return Ok(serde_json::json!({
                "ok": true,
                "action": "assert",
                "matched": true,
                "elapsed_ms": started.elapsed().as_millis() as u64,
                "condition": cond.describe(),
                "state": state,
            }));
        }
        Err(CoreError::with_details(
            "ASSERT_FAILED",
            format!(
                "assert did not hold within {timeout:.2}s: {}",
                cond.describe()
            ),
            Some("Re-read the screen (`read_list` / `observe`) and adjust the assertion or add a `timeout`.".into()),
            serde_json::json!({
                "action": "assert",
                "condition": cond.describe(),
                "timeout": timeout,
                "state": state,
            }),
        ))
    }

    /// `when` flow step: evaluate a condition, then run the `then` (or `else`) branch.
    async fn flow_when(
        &self,
        step: &Value,
        args: Option<&Map<String, Value>>,
        opts: &BatchOptions,
        base_index: usize,
        vars: &Map<String, Value>,
        depth: u8,
    ) -> CoreResult<(Value, Map<String, Value>, bool)> {
        if depth >= FLOW_MAX_DEPTH {
            return Err(CoreError::with_hint(
                "FLOW_DEPTH_EXCEEDED",
                format!("`when` nesting exceeded {FLOW_MAX_DEPTH} levels"),
                "Flatten the flow; deep nesting usually hides a loop that belongs in `script`.",
            ));
        }
        // Validate branch schema strictly upfront: reject non-array `then`/`else` branches!
        for branch_field in ["then", "steps", "else", "else_steps"] {
            if let Some(val) = step.get(branch_field)
                && !val.is_null()
                && !val.is_array()
            {
                return Err(CoreError::coded(
                    "INVALID_PARAMS",
                    format!("`when` branch `{branch_field}` must be a JSON array of steps."),
                ));
            }
        }
        let cond_val = step
            .get("condition")
            .cloned()
            .unwrap_or_else(|| step.clone());
        let cond = FlowCondition::from_value(&cond_val)?;
        let timeout = parse_flow_optional_nonneg_f64(step, "timeout")?
            .unwrap_or(0.0)
            .clamp(0.0, 300.0);
        let _ = parse_flow_optional_nonneg_f64(step, "interval")?;
        let _ = parse_flow_optional_bool(step, "app_only")?;
        let _ = parse_flow_optional_bool(step, "include_offscreen")?;
        let (matched, state) = Box::pin(self.eval_flow_condition(&cond, timeout, step)).await?;

        let branch_key = if matched { "then" } else { "else" };
        let branch: Vec<Value> = step
            .get(branch_key)
            .or_else(|| step.get(if matched { "steps" } else { "else_steps" }))
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();

        let mut branch_results = Vec::new();
        let mut branch_ok = true;
        let mut branch_fatal_schema = false;
        let mut out_vars = vars.clone();
        if !branch.is_empty() {
            let (res, ok, fatal_schema, updated) = Box::pin(self.run_flow_steps(
                &branch,
                args,
                opts,
                base_index,
                out_vars.clone(),
                depth + 1,
            ))
            .await;
            branch_results = res;
            branch_ok = ok;
            branch_fatal_schema = fatal_schema;
            out_vars = updated;
        }

        Ok((
            serde_json::json!({
                "ok": branch_ok,
                "action": "when",
                "matched": matched,
                "branch": branch_key,
                "condition": cond.describe(),
                "state": state,
                "steps_executed": branch_results.len(),
                "results": branch_results,
            }),
            out_vars,
            branch_fatal_schema,
        ))
    }

    /// Poll the AX tree until `cond` holds or `timeout` elapses.
    async fn eval_flow_condition(
        &self,
        cond: &FlowCondition,
        timeout: f64,
        step: &Value,
    ) -> CoreResult<(bool, Value)> {
        let interval = if timeout > 0.0 {
            step.get("interval")
                .and_then(Value::as_f64)
                .unwrap_or(0.3)
                .clamp(0.05, 5.0)
        } else {
            0.0
        };
        let app_only = step
            .get("app_only")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let include_offscreen = step
            .get("include_offscreen")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let deadline = Instant::now() + Duration::from_secs_f64(timeout);
        loop {
            let raw = Box::pin(self.read(
                app_only,
                include_offscreen,
                cond.needs_identifier(),
                false,
                Some(300),
            ))
            .await?;
            let elements = raw
                .get("elements")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let state = cond.evaluate(&elements);
            if state.matched {
                return Ok((true, state.to_json()));
            }
            if Instant::now() >= deadline {
                return Ok((false, state.to_json()));
            }
            tokio::time::sleep(Duration::from_secs_f64(interval.max(0.05))).await;
        }
    }

    /// Poll observations until all specified postconditions match
    /// (`text`, `label`, `identifier`, `gone_text`, `gone_identifier`, `screen_changed`).
    pub async fn wait(&self, opts: &WaitOptions) -> CoreResult<Value> {
        let timeout = parse_validated_duration("timeout", opts.timeout, 15.0, 0.0, 3600.0)?;
        let raw_interval = parse_validated_duration("interval", opts.interval, 0.6, 0.0, 300.0)?;
        let interval = raw_interval.max(Duration::from_millis(100));
        let mut baseline_sha = if let Some(ref obs_id) = opts.since_observation_id {
            let st = self.state.lock().await;
            if st
                .last_observation
                .as_ref()
                .is_some_and(|o| o.observation_id == *obs_id)
            {
                st.last_observation.as_ref().map(|o| o.image_sha256.clone())
            } else {
                None
            }
        } else {
            self.state
                .lock()
                .await
                .last_observation
                .as_ref()
                .map(|o| o.image_sha256.clone())
        };

        let start = Instant::now();
        let mut push_rx: Option<tokio::sync::broadcast::Receiver<DarwinPushEvent>> = None;
        let only_screen_changed = opts.screen_changed
            && opts.text.is_none()
            && opts.label.is_none()
            && opts.gone_text.is_none()
            && opts.identifier.is_none()
            && opts.gone_identifier.is_none();
        let mut polls = 0u64;
        loop {
            polls = polls.saturating_add(1);
            let mut poll_ctx = current_call_context();
            if polls > 1 {
                poll_ctx.suppress_unchanged_screenshots = true;
            }
            let obs = TRAJECTORY_CALL_CONTEXT
                .scope(
                    poll_ctx,
                    self.observe(&ObserveOptions {
                        method: opts.method.clone(),
                        elements_mode: only_screen_changed.then(|| "none".to_string()),
                        ocr_lang: opts.ocr_lang.clone(),
                        max_dim: opts.max_dim,
                        point_coords: opts.point_coords,
                        include_image: opts.include_image,
                        image_format: opts.image_format.clone(),
                        image_quality: opts.image_quality,
                        skip_icon_detector: true,
                        session_key: opts.session_key.clone(),
                        ..Default::default()
                    }),
                )
                .await?;

            // Evaluate ALL specified predicates with logical AND.
            let mut matched = true;
            if opts.screen_changed {
                if let Some(ref base) = baseline_sha {
                    if *base == obs.screenshot_sha256 {
                        matched = false;
                    }
                } else {
                    baseline_sha = Some(obs.screenshot_sha256.clone());
                    matched = false;
                }
            }
            if matched && let Some(needle) = opts.text.as_ref().or(opts.label.as_ref()) {
                let low = needle.to_lowercase();
                if !obs
                    .elements
                    .iter()
                    .any(|e| e.label.to_lowercase().contains(&low))
                {
                    matched = false;
                }
            }
            if matched && let Some(ref gone) = opts.gone_text {
                let low = gone.to_lowercase();
                if obs
                    .elements
                    .iter()
                    .any(|e| e.label.to_lowercase().contains(&low))
                {
                    matched = false;
                }
            }
            if matched && (opts.identifier.is_some() || opts.gone_identifier.is_some()) {
                let ax_elements_opt = match self.read_ax_normalized(None, true, false, false).await
                {
                    Ok((_, screen)) => Some(screen.elements),
                    Err(_) => None,
                };
                if let Some(ref ident) = opts.identifier {
                    let found_in_ax = ax_elements_opt.as_ref().is_some_and(|els| {
                        els.iter()
                            .any(|e| e.identifier.as_deref() == Some(ident.as_str()))
                    });
                    let found_in_obs = obs
                        .elements
                        .iter()
                        .any(|e| e.identifier.as_deref() == Some(ident.as_str()));
                    if !found_in_ax && !found_in_obs {
                        matched = false;
                    }
                }
                if matched && let Some(ref gone_ident) = opts.gone_identifier {
                    let present_in_ax = ax_elements_opt.as_ref().is_some_and(|els| {
                        els.iter()
                            .any(|e| e.identifier.as_deref() == Some(gone_ident.as_str()))
                    });
                    let present_in_obs = obs
                        .elements
                        .iter()
                        .any(|e| e.identifier.as_deref() == Some(gone_ident.as_str()));
                    if present_in_ax || present_in_obs {
                        matched = false;
                    }
                }
            }

            let last_obs = Some(obs);
            if matched {
                return Ok(serde_json::json!({
                    "ok": true,
                    "matched": true,
                    "elapsed_s": start.elapsed().as_secs_f64(),
                    "observation": last_obs,
                }));
            }
            if start.elapsed() >= timeout {
                return Ok(serde_json::json!({
                    "ok": false,
                    "matched": false,
                    "timeout": true,
                    "elapsed_s": start.elapsed().as_secs_f64(),
                    "observation": last_obs,
                }));
            }
            if push_rx.is_none() {
                push_rx = self.backend.subscribe_push_events().await;
            }
            let rem = timeout.saturating_sub(start.elapsed());
            Self::sleep_or_push_wakeup(
                interval.min(rem).max(Duration::from_millis(5)),
                &mut push_rx,
            )
            .await;
        }
    }

    /// Release virtual HID keyboard and wait for human Face ID / PIN / manual auth completion.
    pub async fn wait_auth(&self, opts: &WaitAuthOptions) -> CoreResult<Value> {
        self.check_admitted_async(opts.session_key.as_deref())
            .await?;

        let timeout = parse_validated_duration("timeout", opts.timeout, 120.0, 0.0, 3600.0)?;
        let raw_interval = parse_validated_duration("interval", opts.interval, 0.5, 0.0, 300.0)?;
        let interval = raw_interval.max(Duration::from_millis(100));
        let threshold = opts.threshold.unwrap_or(DEFAULT_WAIT_AUTH_THRESHOLD);
        if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                format!("threshold must be a finite number in 0.0..=1.0 (got {threshold:?})."),
            ));
        }
        let settle =
            parse_validated_duration("settle", opts.settle, DEFAULT_WAIT_AUTH_SETTLE, 0.0, 300.0)?;
        let settle_delay = match opts.settle_delay {
            Some(d) => Some(parse_validated_duration(
                "settle_delay",
                Some(d),
                d,
                0.0,
                300.0,
            )?),
            None => None,
        };
        let ignore_top = opts
            .ignore_top_ratio
            .unwrap_or(DEFAULT_WAIT_AUTH_IGNORE_TOP_RATIO);
        if !ignore_top.is_finite() || !(0.0..=1.0).contains(&ignore_top) {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                format!(
                    "ignore_top_ratio must be a finite number in 0.0..=1.0 (got {ignore_top:?})."
                ),
            ));
        }
        let pixel_delta = opts.pixel_delta.unwrap_or(16);

        // Immediately restore the iOS software keyboard so the human can type a PIN/password
        self.sleep_hid_and_display_and_mark().await;

        let udid = self.resolve_device_udid().await;
        let start = Instant::now();
        let mut push_rx: Option<tokio::sync::broadcast::Receiver<DarwinPushEvent>> = None;
        if opts.until_unlocked {
            while start.elapsed() < timeout {
                if let Ok(info) = self.backend.status().await {
                    if info.locked == Some(false) {
                        if let Some(d) = settle_delay {
                            tokio::time::sleep(d).await;
                        }
                        let obs = self
                            .observe(&ObserveOptions {
                                output_path: opts.output_path.clone(),
                                max_dim: opts.max_dim,
                                point_coords: opts.point_coords,
                                include_image: opts.include_image,
                                image_format: opts.image_format.clone(),
                                image_quality: opts.image_quality,
                                session_key: opts.session_key.clone(),
                                ..Default::default()
                            })
                            .await?;
                        let resume_tok = self.issue_resume_token(&udid, "wait_auth_unlocked", 300);
                        self.write_operator_resume_token(&resume_tok.token);
                        return Ok(serde_json::json!({
                            "ok": true,
                            "completed": true,
                            "reason": "unlocked",
                            "elapsed_s": start.elapsed().as_secs_f64(),
                            "observation": obs,
                        }));
                    }
                }
                if push_rx.is_none() {
                    push_rx = self.backend.subscribe_push_events().await;
                }
                let rem = timeout.saturating_sub(start.elapsed());
                Self::sleep_or_push_wakeup(
                    interval.min(rem).max(Duration::from_millis(5)),
                    &mut push_rx,
                )
                .await;
            }
            return Ok(serde_json::json!({
                "ok": false,
                "completed": false,
                "timeout": true,
                "elapsed_s": start.elapsed().as_secs_f64(),
            }));
        }

        let baseline_png = self.capture_fast_screenshot(true).await?;
        let baseline_rgb = decode_rgb(&baseline_png)?;
        let mut changed_seen = false;
        let mut prev_rgb = baseline_rgb.clone();
        let mut settle_start: Option<Instant> = None;

        while start.elapsed() < timeout {
            if push_rx.is_none() {
                push_rx = self.backend.subscribe_push_events().await;
            }
            let rem = timeout.saturating_sub(start.elapsed());
            Self::sleep_or_push_wakeup(
                interval.min(rem).max(Duration::from_millis(5)),
                &mut push_rx,
            )
            .await;
            let cur_png = self.capture_fast_screenshot(true).await?;
            let cur_rgb = decode_rgb(&cur_png)?;
            let diff_base = compute_visual_diff(&baseline_rgb, &cur_rgb, ignore_top, pixel_delta)?;
            if diff_base.changed_pixel_ratio >= threshold {
                changed_seen = true;
            }
            if changed_seen {
                let diff_prev = compute_visual_diff(&prev_rgb, &cur_rgb, ignore_top, pixel_delta)?;
                if diff_prev.changed_pixel_ratio < opts.settle_threshold.unwrap_or(0.015) {
                    let since = *settle_start.get_or_insert_with(Instant::now);
                    if since.elapsed() >= settle {
                        let obs = self
                            .observe(&ObserveOptions {
                                output_path: opts.output_path.clone(),
                                max_dim: opts.max_dim,
                                point_coords: opts.point_coords,
                                include_image: opts.include_image,
                                image_format: opts.image_format.clone(),
                                image_quality: opts.image_quality,
                                session_key: opts.session_key.clone(),
                                ..Default::default()
                            })
                            .await?;
                        let resume_tok =
                            self.issue_resume_token(&udid, "wait_auth_visual_settled", 300);
                        self.write_operator_resume_token(&resume_tok.token);
                        return Ok(serde_json::json!({
                            "ok": true,
                            "completed": true,
                            "reason": "visual_settled",
                            "elapsed_s": start.elapsed().as_secs_f64(),
                            "observation": obs,
                        }));
                    }
                } else {
                    settle_start = None;
                }
            }
            prev_rgb = cur_rgb;
        }

        Ok(serde_json::json!({
            "ok": false,
            "completed": false,
            "timeout": true,
            "elapsed_s": start.elapsed().as_secs_f64(),
        }))
    }

    /// Push a local file onto the device (mutating action).
    pub async fn push_file(
        &self,
        local_path: &Path,
        remote_path: &str,
        domain: FileDomain,
        identifier: Option<&str>,
        transport: FileTransport,
        session_key: Option<&str>,
    ) -> CoreResult<Value> {
        self.check_admitted_async(session_key).await?;
        let confined_local = self.confine_host_path_in_runtime_dir(local_path, true)?;
        let _ = self.policy.check_action(
            "push_file",
            &serde_json::json!({ "local_path": confined_local, "remote_path": remote_path }),
            identifier,
            false,
            false,
        )?;
        let bytes = self
            .backend
            .push_file(&confined_local, remote_path, domain, identifier, transport)
            .await?;
        Ok(serde_json::json!({
            "ok": true,
            "bytes_written": bytes,
            "remote_path": remote_path,
        }))
    }

    /// Pull a remote file from the device (read-only).
    pub async fn pull_file(
        &self,
        remote_path: &str,
        local_path: &Path,
        overwrite: bool,
        domain: FileDomain,
        identifier: Option<&str>,
        transport: FileTransport,
    ) -> CoreResult<Value> {
        let confined_local = self.confine_host_path_in_runtime_dir(local_path, false)?;
        if let Some(parent) = confined_local.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let bytes = self
            .backend
            .pull_file(
                remote_path,
                &confined_local,
                overwrite,
                domain,
                identifier,
                transport,
            )
            .await?;
        Ok(serde_json::json!({
            "ok": true,
            "bytes_read": bytes,
            "local_path": confined_local,
        }))
    }

    /// Open a web or custom-scheme deep link URL (routed through `act(action="open_url")`
    /// with full `ControlPolicy`, `control_lock`, `estop`, `HardwareKillSwitch`, and
    /// `ApprovalBroker` enforcement).
    pub async fn open_url(
        &self,
        url: &str,
        bundle_id: Option<&str>,
        confirm_risky: bool,
        approval_card_id: Option<String>,
        session_key: Option<String>,
    ) -> CoreResult<Value> {
        Box::pin(self.act(&PhoneAction {
            action: Some("open_url".into()),
            uri: Some(url.to_string()),
            bundle_id: bundle_id.map(ToString::to_string),
            confirm_risky,
            approval_card_id,
            session_key,
            ..Default::default()
        }))
        .await
    }

    /// Install or upgrade a local app bundle (`.ipa` / `.app` / `.apk`) via
    /// `act(action="install_app")` with risky-action / human-approval gating.
    pub async fn install_app(
        &self,
        local_path: &Path,
        upgrade: bool,
        confirm_risky: bool,
        approval_card_id: Option<String>,
        session_key: Option<String>,
    ) -> CoreResult<Value> {
        Box::pin(self.act(&PhoneAction {
            action: Some("install_app".into()),
            local_path: Some(local_path.to_string_lossy().into_owned()),
            upgrade: Some(upgrade),
            confirm_risky,
            approval_card_id,
            session_key,
            ..Default::default()
        }))
        .await
    }

    /// Uninstall an installed non-system application by bundle/package ID via
    /// `act(action="uninstall_app")` (blocks `com.apple.*` and requires risky-action approval).
    pub async fn uninstall_app(
        &self,
        bundle_id: &str,
        confirm_risky: bool,
        approval_card_id: Option<String>,
        session_key: Option<String>,
    ) -> CoreResult<Value> {
        Box::pin(self.act(&PhoneAction {
            action: Some("uninstall_app".into()),
            bundle_id: Some(bundle_id.to_string()),
            confirm_risky,
            approval_card_id,
            session_key,
            ..Default::default()
        }))
        .await
    }

    /// Pin simulated GPS coordinates `(lat, lon)` via `act(action="set_location")`.
    pub async fn set_location(
        &self,
        lat: f64,
        lon: f64,
        session_key: Option<String>,
    ) -> CoreResult<Value> {
        Box::pin(self.act(&PhoneAction {
            action: Some("set_location".into()),
            latitude: Some(lat),
            longitude: Some(lon),
            session_key,
            ..Default::default()
        }))
        .await
    }

    /// Clear simulated GPS location via `act(action="clear_location")`.
    pub async fn clear_location(&self, session_key: Option<String>) -> CoreResult<Value> {
        Box::pin(self.act(&PhoneAction {
            action: Some("clear_location".into()),
            session_key,
            ..Default::default()
        }))
        .await
    }

    /// List built-in simulated location scenarios advertised by the device (read-only).
    pub async fn list_location_scenarios(&self) -> CoreResult<Value> {
        let scenarios = self.backend.list_location_scenarios().await?;
        Ok(serde_json::json!({
            "ok": true,
            "count": scenarios.len(),
            "scenarios": scenarios,
        }))
    }

    /// Read active UI appearance (`"light"` or `"dark"`, read-only).
    pub async fn get_appearance(&self) -> CoreResult<Value> {
        let appearance = self.backend.get_appearance().await?;
        Ok(serde_json::json!({
            "ok": true,
            "appearance": appearance,
        }))
    }

    /// Switch UI appearance (`"light"` or `"dark"`) via `act(action="set_appearance")`.
    pub async fn set_appearance(
        &self,
        style: &str,
        session_key: Option<String>,
    ) -> CoreResult<Value> {
        Box::pin(self.act(&PhoneAction {
            action: Some("set_appearance".into()),
            appearance: Some(style.to_string()),
            session_key,
            ..Default::default()
        }))
        .await
    }

    /// List files in a remote device directory (read-only).
    pub async fn list_files(
        &self,
        domain: FileDomain,
        identifier: Option<&str>,
        remote_path: &str,
    ) -> CoreResult<Value> {
        let entries = self
            .backend
            .list_files(domain, identifier, remote_path)
            .await?;
        Ok(serde_json::json!({
            "ok": true,
            "domain": domain,
            "identifier": identifier,
            "remote_path": remote_path,
            "count": entries.len(),
            "entries": entries,
        }))
    }

    /// Capture live network packets via `pcapd`, confining any `output_path` strictly inside
    /// `self.runtime_dir` and scrubbing the JSON summary with [`redact_json_for_logging`].
    pub async fn capture_traffic(
        &self,
        duration_secs: f64,
        max_packets: usize,
        output_path: Option<&str>,
        process_filter: Option<&str>,
    ) -> CoreResult<Value> {
        if !duration_secs.is_finite() || duration_secs <= 0.0 {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                format!("duration_secs must be a positive finite number, got {duration_secs}"),
            ));
        }
        let dur = Duration::from_secs_f64(duration_secs.clamp(0.1, 120.0));
        let max_pkts = max_packets.clamp(1, MAX_TRAFFIC_CAPTURE_PACKETS);
        let confined_pcap = match output_path.map(str::trim).filter(|s| !s.is_empty()) {
            Some(raw) => {
                let confined = self.confine_host_path_in_runtime_dir(Path::new(raw), false)?;
                if let Some(parent) = confined.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                Some(confined)
            }
            None => None,
        };
        let raw_report = self
            .backend
            .capture_traffic(dur, max_pkts, confined_pcap.as_deref(), process_filter)
            .await?;
        let mitm_exchanges = {
            let st = self.state.lock().await;
            st.active_mitm_proxy.as_ref().map(|h| h.exchanges())
        };
        let mut redacted = redact_json_for_logging(&raw_report);
        if let Some(obj) = redacted.as_object_mut() {
            obj.entry("ok".to_string()).or_insert(Value::Bool(true));
            if let Some(exchanges) = mitm_exchanges {
                let capped: Vec<_> = exchanges.into_iter().take(max_pkts).collect();
                let ex_val = redact_json_for_logging(&serde_json::to_value(&capped)?);
                obj.insert("httpExchanges".to_string(), ex_val);
            }
        }
        Ok(redacted)
    }

    /// Read structured Dynamic Island and Lock Screen Live Activity cards (`C3.6`, read-only).
    pub async fn live_activities(&self) -> CoreResult<Value> {
        let items: Vec<LiveActivityInfo> = self.backend.live_activities().await?;
        Ok(serde_json::json!({
            "ok": true,
            "count": items.len(),
            "activities": items,
        }))
    }

    /// Start, stop, inspect, or export Root CA for the pure-Rust Wi-Fi HTTP/HTTPS MITM proxy.
    pub async fn mitm_proxy(
        &self,
        action: &str,
        listen_addr: Option<&str>,
        export_dir: Option<&str>,
        clear: bool,
    ) -> CoreResult<Value> {
        let op = action.trim().to_ascii_lowercase();
        let ca_store_dir = self.runtime_dir.join("mitm-ca");
        match op.as_str() {
            "start" => {
                let estop = self.estop_status()?;
                if estop.active {
                    return Err(CoreError::with_details(
                        "ESTOP_ACTIVE",
                        "Emergency stop (E-STOP) is active; refusing to start MITM proxy.",
                        None,
                        serde_json::json!({ "estop": estop }),
                    ));
                }
                let (paused, pause_reason) = self.policy.is_paused();
                if paused {
                    return Err(CoreError::with_details(
                        "PAUSED_BY_HUMAN",
                        "Agent control is paused for human takeover; cannot start MITM proxy.",
                        None,
                        serde_json::json!({ "pause_reason": pause_reason }),
                    ));
                }
                if !self.policy.allow_control {
                    return Err(CoreError::coded(
                        "CONTROL_DISABLED",
                        "Starting the MITM HTTP/HTTPS capture proxy requires --allow-control.",
                    ));
                }
                let raw_bind = listen_addr
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("127.0.0.1:8899");
                let bind_addr: std::net::SocketAddr = raw_bind.parse().map_err(|e| {
                    CoreError::coded(
                        "INVALID_PARAMS",
                        format!("invalid MITM listen address {raw_bind:?}: {e}"),
                    )
                })?;
                let cfg = MitmProxyConfig {
                    bind_addr,
                    ca_dir: Some(ca_store_dir.clone()),
                    proxy_host_hint: Some(raw_bind.to_string()),
                    ..Default::default()
                };
                let handle = MitmTrafficProxy::start(cfg).await?;
                let actual_addr = handle.listen_addr();
                let auth_token = handle.proxy_auth_token().map(ToOwned::to_owned);
                let fingerprint = handle.ca().ca_fingerprint_sha256();
                let exported =
                    if let Some(raw_exp) = export_dir.map(str::trim).filter(|s| !s.is_empty()) {
                        Some(self.export_mitm_ca_artifacts(
                            handle.ca(),
                            raw_exp,
                            Some(&actual_addr.to_string()),
                        )?)
                    } else {
                        None
                    };
                {
                    let mut st = self.state.lock().await;
                    if let Some(prev) = st.active_mitm_proxy.take() {
                        prev.shutdown();
                    }
                    st.active_mitm_proxy = Some(handle);
                }
                Ok(serde_json::json!({
                    "ok": true,
                    "action": "start",
                    "running": true,
                    "listen_addr": actual_addr.to_string(),
                    "proxy_auth_required": auth_token.is_some(),
                    "proxy_auth_token": auth_token,
                    "ca_fingerprint_sha256": fingerprint,
                    "exported": exported,
                    "setup_urls": {
                        "mobileconfig": "http://agent-iphone.mitm/profile.mobileconfig",
                        "cert_pem": "http://agent-iphone.mitm/cert.pem",
                        "pac": "http://agent-iphone.mitm/proxy.pac",
                    }
                }))
            }
            "stop" => {
                let (paused, pause_reason) = self.policy.is_paused();
                if paused {
                    return Err(CoreError::with_details(
                        "PAUSED_BY_HUMAN",
                        "Agent control is paused for human takeover; cannot stop MITM proxy.",
                        None,
                        serde_json::json!({ "pause_reason": pause_reason }),
                    ));
                }
                if !self.policy.allow_control {
                    return Err(CoreError::coded(
                        "CONTROL_DISABLED",
                        "Stopping the MITM HTTP/HTTPS capture proxy requires --allow-control.",
                    ));
                }
                let prev = self.state.lock().await.active_mitm_proxy.take();
                if let Some(handle) = prev {
                    let addr = handle.listen_addr().to_string();
                    let exchanges = handle.exchanges();
                    let count = exchanges.len();
                    handle.shutdown();
                    Ok(serde_json::json!({
                        "ok": true,
                        "action": "stop",
                        "running": false,
                        "stopped_addr": addr,
                        "captured_exchanges": count,
                    }))
                } else {
                    Ok(serde_json::json!({
                        "ok": true,
                        "action": "stop",
                        "running": false,
                        "captured_exchanges": 0,
                    }))
                }
            }
            "status" | "exchanges" | "" => {
                if clear {
                    let (paused, pause_reason) = self.policy.is_paused();
                    if paused {
                        return Err(CoreError::with_details(
                            "PAUSED_BY_HUMAN",
                            "Agent control is paused for human takeover; cannot clear MITM exchanges.",
                            None,
                            serde_json::json!({ "pause_reason": pause_reason }),
                        ));
                    }
                    if !self.policy.allow_control {
                        return Err(CoreError::coded(
                            "CONTROL_DISABLED",
                            "Clearing captured MITM exchanges requires --allow-control.",
                        ));
                    }
                }
                let st = self.state.lock().await;
                if let Some(ref handle) = st.active_mitm_proxy {
                    let exchanges = handle.exchanges();
                    let pinned = handle.pinned_passthrough_hosts();
                    let fingerprint = handle.ca().ca_fingerprint_sha256();
                    let addr = handle.listen_addr().to_string();
                    if clear {
                        handle.clear_exchanges();
                    }
                    let redacted_ex = redact_json_for_logging(&serde_json::to_value(&exchanges)?);
                    Ok(serde_json::json!({
                        "ok": true,
                        "running": true,
                        "listen_addr": addr,
                        "ca_fingerprint_sha256": fingerprint,
                        "pinned_passthrough_hosts": pinned,
                        "count": exchanges.len(),
                        "exchanges": redacted_ex,
                    }))
                } else {
                    Ok(serde_json::json!({
                        "ok": true,
                        "running": false,
                        "count": 0,
                        "exchanges": [],
                    }))
                }
            }
            "export_ca" | "export-ca" => {
                let ca = MitmCertificateAuthority::load_or_generate(&ca_store_dir)?;
                let target_dir = export_dir
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("mitm-export");
                let exported = self.export_mitm_ca_artifacts(&ca, target_dir, listen_addr)?;
                Ok(serde_json::json!({
                    "ok": true,
                    "action": "export_ca",
                    "ca_fingerprint_sha256": ca.ca_fingerprint_sha256(),
                    "exported": exported,
                }))
            }
            other => Err(CoreError::coded(
                "INVALID_PARAMS",
                format!(
                    "unsupported mitm_proxy action {other:?}; expected start, stop, status, exchanges, or export_ca"
                ),
            )),
        }
    }

    fn export_mitm_ca_artifacts(
        &self,
        ca: &MitmCertificateAuthority,
        raw_export_dir: &str,
        proxy_hint: Option<&str>,
    ) -> CoreResult<Value> {
        let dir = self.confine_host_path_in_runtime_dir(Path::new(raw_export_dir), false)?;
        std::fs::create_dir_all(&dir)?;
        let cert_pem_path = dir.join("agent-iphone-ca.pem");
        let mobileconfig_path = dir.join("agent-iphone-ca.mobileconfig");
        write_0600_bytes(&cert_pem_path, ca.ca_cert_pem().as_bytes())?;
        write_0600_bytes(
            &mobileconfig_path,
            &ca.generate_ios_ca_mobileconfig(proxy_hint),
        )?;
        Ok(serde_json::json!({
            "dir": dir.display().to_string(),
            "cert_pem_path": cert_pem_path.display().to_string(),
            "mobileconfig_path": mobileconfig_path.display().to_string(),
        }))
    }

    /// Execute the autonomous goal-driven multimodal VLM sub-agent pilot loop (`Section 2 #5`),
    /// driving `PhoneClient::observe` (SoM JPEG) and `PhoneClient::act` under 100% policy,
    /// `estop`, `HardwareKillSwitch`, `ApprovalBroker`, loop-breaker, and Commit-Guard enforcement.
    pub async fn run_pilot(&self, cfg: &PilotConfig) -> CoreResult<Value> {
        // B1: Enforce control, pause, E-STOP, and pilot endpoint/secret policy
        // BEFORE resolving any host secret or capturing/sending any device observation!
        let estop = self.estop_status()?;
        if estop.active {
            return Err(CoreError::with_details(
                "ESTOP_ACTIVE",
                "Emergency stop (E-STOP) is active; refusing to run VLM pilot.",
                None,
                serde_json::json!({ "estop": estop }),
            ));
        }
        let (paused, pause_reason) = self.policy.is_paused();
        if paused {
            return Err(CoreError::with_details(
                "PAUSED_BY_HUMAN",
                "Agent control is paused for human takeover; cannot run VLM pilot.",
                None,
                serde_json::json!({ "pause_reason": pause_reason }),
            ));
        }
        if !self.policy.allow_control {
            return Err(CoreError::coded(
                "CONTROL_DISABLED",
                "Autonomous VLM pilot requires --allow-control.",
            ));
        }
        crate::pilot::validate_pilot_config_policy(cfg)?;

        let report = VlmPilot::run_with_secrets(
            self,
            cfg,
            &UreqPilotModelClient,
            self.secret_provider.as_ref(),
        )
        .await?;
        let completed = matches!(report.outcome, PilotOutcome::Completed { .. });
        let mut val = serde_json::to_value(&report)?;
        if let Some(obj) = val.as_object_mut() {
            obj.insert("ok".into(), Value::Bool(completed));
        }
        Ok(val)
    }

    /// Inspect mounted Cryptexes and return specifically the mounted DeveloperDiskImage cryptex (`C1.7`).
    pub async fn ddi_status(&self) -> CoreResult<Value> {
        let cryptexes = self.mounted_cryptexes().await?;
        let ddi = find_mounted_ddi_cryptex(&cryptexes);
        let list: Vec<Value> = cryptexes
            .into_iter()
            .map(|(variant, version)| serde_json::json!({ "variant": variant, "version": version }))
            .collect();
        Ok(serde_json::json!({
            "ok": true,
            "mounted": ddi.is_some(),
            "ddi_cryptex": ddi.map(|(variant, version)| serde_json::json!({
                "variant": variant,
                "version": version,
            })),
            "mounted_cryptexes": list,
        }))
    }

    /// Zero-config DeveloperDiskImage auto-resolver, downloader, and mounter (`C1.7`).
    ///
    /// When `ddi_dir` is `None`, queries the connected device's iOS version, checks local Xcode
    /// `/Library/Developer/DeveloperDiskImages` and `<base_runtime_dir>/ddi-cache`, or downloads
    /// and validates the matching DDI bundle before mounting via `install_cryptex_ddi_dir`.
    pub async fn auto_mount_ddi(
        &self,
        ddi_dir: Option<&Path>,
        base_url_override: Option<&str>,
    ) -> CoreResult<Value> {
        let (paused, pause_reason) = self.policy.is_paused();
        if paused {
            return Err(CoreError::with_details(
                "PAUSED_BY_HUMAN",
                "Agent control is paused for human takeover; cannot install Cryptex DDI.",
                None,
                serde_json::json!({ "pause_reason": pause_reason }),
            ));
        }
        if !self.policy.allow_control {
            return Err(CoreError::coded(
                "CONTROL_DISABLED",
                "auto_mount_ddi requires --allow-control.",
            ));
        }
        if let Some(dir) = ddi_dir {
            // Cryptex1 DDI bundles (iOS 26.4+/27+) contain `Image.dmg.cryptex_info`,
            // `Image.dmg.root_hash`, or a `BuildManifest.plist` declaring `Cryptex1*` entries.
            // PersonalizedDmg bundles (iOS 17..=26.3) may use either flat `Image.dmg` OR
            // Xcode manifest-mapped filenames (e.g. `022-22070-072.dmg`), so delegate detection
            // to `discover_personalized_ddi_assets(dir)` whenever Cryptex markers are absent.
            let bundle_root = if dir.join("Restore").is_dir()
                && dir.join("Restore").join("BuildManifest.plist").is_file()
            {
                dir.join("Restore")
            } else {
                dir.to_path_buf()
            };
            let manifest_declares_cryptex =
                is_cryptex1_build_manifest(&bundle_root.join("BuildManifest.plist"))
                    .unwrap_or(false);
            let has_cryptex_markers = bundle_root.join("Image.dmg.cryptex_info").is_file()
                || bundle_root.join("Image.dmg.root_hash").is_file()
                || manifest_declares_cryptex;
            let is_personalized_dmg =
                !has_cryptex_markers && discover_personalized_ddi_assets(dir).is_ok();
            if is_personalized_dmg {
                self.backend.install_personalized_ddi_dir(dir).await?;
                return Ok(serde_json::json!({
                    "ok": true,
                    "installed": true,
                    "bundle_ready": true,
                    "auto_fetched": false,
                    "mechanism": DdiMountMechanism::PersonalizedDmg.as_str(),
                    "ddi_dir": dir.display().to_string(),
                }));
            }
            let (variant, version) = self.install_cryptex_ddi_dir(dir).await?;
            return Ok(serde_json::json!({
                "ok": true,
                "installed": true,
                "auto_fetched": false,
                "mechanism": DdiMountMechanism::Cryptex.as_str(),
                "variant": variant,
                "version": version,
                "ddi_dir": dir.display().to_string(),
            }));
        }
        let info = self.backend.status().await?;
        let ios_ver = info
            .ios_version
            .as_deref()
            .and_then(IosOsVersion::parse)
            .unwrap_or(IosOsVersion {
                major: 27,
                minor: 0,
                patch: 0,
            });
        let cache_root = self.base_runtime_dir.join("ddi-cache");
        let bundle = ensure_auto_ddi_bundle_for_build(
            ios_ver,
            info.build_version.as_deref(),
            Some(&cache_root),
            base_url_override,
            None,
        )
        .await?;
        match bundle.mechanism {
            DdiMountMechanism::Cryptex => {
                let (variant, version) = self.install_cryptex_ddi_dir(&bundle.dir).await?;
                Ok(serde_json::json!({
                    "ok": true,
                    "installed": true,
                    "auto_fetched": true,
                    "from_cache": bundle.from_cache,
                    "source_url": bundle.source_url,
                    "mechanism": bundle.mechanism.as_str(),
                    "variant": variant,
                    "version": version,
                    "ddi_dir": bundle.dir.display().to_string(),
                }))
            }
            DdiMountMechanism::PersonalizedDmg => {
                self.backend
                    .install_personalized_ddi_dir(&bundle.dir)
                    .await?;
                Ok(serde_json::json!({
                    "ok": true,
                    "installed": true,
                    "bundle_ready": true,
                    "auto_fetched": true,
                    "from_cache": bundle.from_cache,
                    "source_url": bundle.source_url,
                    "mechanism": bundle.mechanism.as_str(),
                    "ddi_dir": bundle.dir.display().to_string(),
                }))
            }
            DdiMountMechanism::LegacyDeveloperDiskImage => Ok(serde_json::json!({
                "ok": true,
                "installed": false,
                "bundle_ready": true,
                "auto_fetched": true,
                "from_cache": bundle.from_cache,
                "source_url": bundle.source_url,
                "mechanism": bundle.mechanism.as_str(),
                "ddi_dir": bundle.dir.display().to_string(),
            })),
        }
    }

    /// Resign a WebDriverAgent `.ipa` in pure Rust (`LC_CODE_SIGNATURE` + DER entitlements +
    /// RFC 5652 CMS) and optionally sideload it onto the device via `install_app` (`C1.3`).
    #[allow(clippy::too_many_arguments)]
    pub async fn resign_and_install_wda(
        &self,
        ipa_bytes: &[u8],
        identity: &SigningIdentity,
        mobileprovision_bytes: &[u8],
        options: &SignIpaOptions,
        install: bool,
        confirm_risky: bool,
        approval_card_id: Option<String>,
        session_key: Option<String>,
    ) -> CoreResult<Value> {
        let report = resign_ipa_with_identity(ipa_bytes, identity, mobileprovision_bytes, options)?;
        let out_dir = self.runtime_dir.join("wda-signed");
        std::fs::create_dir_all(&out_dir)?;
        let signed_path = out_dir.join("WebDriverAgentRunner-signed.ipa");
        write_0600_bytes(&signed_path, &report.ipa_bytes)?;
        let install_result = if install {
            Some(
                self.install_app(
                    &signed_path,
                    true,
                    confirm_risky,
                    approval_card_id,
                    session_key,
                )
                .await?,
            )
        } else {
            None
        };
        Ok(serde_json::json!({
            "ok": true,
            "signed_ipa_path": signed_path.display().to_string(),
            "original_bundle_id": report.original_bundle_id,
            "signed_bundle_id": report.signed_bundle_id,
            "team_id": report.team_id,
            "stripped_plugins": report.stripped_plugins,
            "signed_binaries": report.signed_binaries,
            "installed": install,
            "install_result": install_result,
        }))
    }

    /// Run bounded autonomous BFS UI exploration with built-in financial/destructive safety filters.
    pub async fn explore_ui(&self, opts: ExploreOptions) -> CoreResult<Value> {
        let report = UiExplorer::new().explore(self, opts).await?;
        let mut val = serde_json::to_value(report)?;
        if let Some(obj) = val.as_object_mut() {
            obj.insert("ok".into(), Value::Bool(true));
        }
        Ok(val)
    }

    /// Parse and execute a declarative YAML/JSON UI flow sequentially against this client.
    pub async fn run_flow(&self, content: &str, opts: FlowRunOptions) -> CoreResult<Value> {
        let report = FlowRunner::new(self).run_str(content, &opts).await?;
        Ok(serde_json::to_value(report)?)
    }

    /// Query installed Cryptexes (including mounted DeveloperDiskImage) on the device.
    pub async fn mounted_cryptexes(&self) -> CoreResult<Vec<(String, String)>> {
        self.backend.mounted_cryptexes().await
    }

    /// Personalize and mount a Cryptex1 DeveloperDiskImage bundle from `restore_dir`.
    pub async fn install_cryptex_ddi_dir(
        &self,
        restore_dir: &Path,
    ) -> CoreResult<(String, String)> {
        let (paused, pause_reason) = self.policy.is_paused();
        if paused {
            return Err(CoreError::with_details(
                "PAUSED_BY_HUMAN",
                "Agent control is paused for human takeover; cannot install Cryptex DDI.",
                None,
                serde_json::json!({ "pause_reason": pause_reason }),
            ));
        }
        if !self.policy.allow_control {
            return Err(CoreError::coded(
                "CONTROL_DISABLED",
                "install_cryptex_ddi_dir requires --allow-control.",
            ));
        }
        self.backend.install_cryptex_ddi_dir(restore_dir).await
    }

    /// Control or inspect iPhone Do Not Disturb / Focus status.
    ///
    /// iOS CoreDevice does not expose a Focus/DND mutation service, so mutating calls
    /// (`on` / `off` / `toggle`) fail honestly with `DND_DEVICE_UNSUPPORTED` rather than
    /// returning a synthetic `ok: true` no-op.
    pub async fn dnd(
        &self,
        action: &str,
        focus: Option<&str>,
        _control: Option<&str>,
        session_key: Option<&str>,
    ) -> CoreResult<Value> {
        let op = action.trim().to_ascii_lowercase();
        if op == "status" {
            let prev = self.state.lock().await.previous_focus.clone();
            return Ok(serde_json::json!({
                "ok": true,
                "action": "status",
                "supported": false,
                "applied_to_device": false,
                "previous_focus": prev,
                "reason": "iOS CoreDevice does not expose a Focus/Do Not Disturb mutation service.",
            }));
        }
        self.check_admitted_async(session_key).await?;
        let _ = self.policy.check_action(
            "dnd",
            &serde_json::json!({ "action": op }),
            None,
            false,
            false,
        )?;
        let target_focus = focus.unwrap_or("Do Not Disturb").to_string();
        if matches!(
            op.as_str(),
            "on" | "off" | "toggle" | "enable" | "disable" | "set"
        ) {
            return Err(CoreError::with_details(
                "DND_DEVICE_UNSUPPORTED",
                format!(
                    "dnd({op:?}, focus={target_focus:?}) is unsupported on iOS CoreDevice: iOS CoreDevice does not expose a Focus/Do Not Disturb mutation service."
                ),
                Some(
                    "Toggle Focus/Do Not Disturb via Control Center UI automation (swipe from top-right + tap Focus) or an iOS Shortcut."
                        .to_string(),
                ),
                serde_json::json!({
                    "action": op,
                    "focus": target_focus,
                    "supported": false,
                    "applied_to_device": false,
                }),
            ));
        }
        Err(CoreError::coded(
            "INVALID_PARAMS",
            "dnd action must be 'on', 'off', 'toggle', or 'status'",
        ))
    }

    /// Syslog start / read / stop / status facade.
    pub async fn syslog(&self, action: &str, filter: &SyslogFilter) -> CoreResult<Value> {
        match action.trim().to_ascii_lowercase().as_str() {
            "start" => {
                let st = self.backend.syslog_start(filter.pid).await?;
                Ok(serde_json::json!({ "ok": true, "status": st }))
            }
            "read" => {
                let entries = self.backend.syslog_read(filter).await?;
                let latest_seq = entries.last().map(|e| e.seq);
                let status = self.backend.syslog_status().await?;
                // The trace lives in the session that started it. A one-shot CLI
                // dies between `start` and `read`, so the next process sees an
                // empty buffer and would otherwise report a healthy zero.
                let hint = if entries.is_empty() && !status.running {
                    Some(
                        "No syslog capture is running in this process. `syslog start` only lives as long as the process that issued it, so run `agent-iphone daemon start --detach` and issue both commands against that daemon, or use `syslog` from `repl`.",
                    )
                } else {
                    None
                };
                let mut out = serde_json::json!({
                    "ok": true,
                    "count": entries.len(),
                    "latest_seq": latest_seq,
                    "running": status.running,
                    "entries": entries,
                });
                if let Some(hint) = hint {
                    out["hint"] = serde_json::json!(hint);
                }
                Ok(out)
            }
            "stop" => {
                let st = self.backend.syslog_stop().await?;
                Ok(serde_json::json!({ "ok": true, "status": st }))
            }
            "status" => {
                let st = self.backend.syslog_status().await?;
                Ok(serde_json::json!({ "ok": true, "status": st }))
            }
            other => Err(CoreError::coded(
                "INVALID_PARAMS",
                format!(
                    "unsupported syslog action {other:?}; expected start, read, stop, or status"
                ),
            )),
        }
    }

    /// Map an interface orientation string to the ISO BMFF `tkhd` clockwise rotation angle
    /// needed to display raw hardware-portrait HEVC frames upright.
    pub fn recording_rotation_for_orientation(orientation: &str) -> u16 {
        match orientation.trim().to_ascii_lowercase().as_str() {
            "landscape_left" | "landscapeleft" => 270,
            "landscape_right" | "landscaperight" => 90,
            "portrait_upside_down" | "portraitupsidedown" => 180,
            _ => 0,
        }
    }

    /// Screen recording start / stop / status facade (live HEVC RTP → ISO-BMFF MP4 without ffmpeg).
    pub async fn record(
        &self,
        action: &str,
        output_path: Option<&str>,
        display_id: Option<u32>,
        rotation: Option<u16>,
        max_seconds: Option<f64>,
    ) -> CoreResult<Value> {
        match action.trim().to_ascii_lowercase().as_str() {
            "start" => {
                let rec_dir = self.runtime_dir.join("recordings");
                std::fs::create_dir_all(&rec_dir)?;
                let name = output_path
                    .and_then(|p| Path::new(p).file_name())
                    .and_then(|s| s.to_str())
                    .unwrap_or("recording.mp4");
                let path = rec_dir.join(name);
                let resolved_rotation = match rotation {
                    Some(r) => r,
                    None => {
                        let cached_orient = {
                            let guard = self.state.lock().await;
                            guard.last_geometry.as_ref().map(|g| g.orientation.clone())
                        };
                        let orient = match cached_orient {
                            Some(o) if !o.trim().is_empty() => o,
                            _ => self
                                .ensure_geometry()
                                .await
                                .map(|g| g.orientation)
                                .unwrap_or_else(|_| "portrait".to_string()),
                        };
                        Self::recording_rotation_for_orientation(&orient)
                    }
                };
                let st = self
                    .backend
                    .record_start(
                        path.clone(),
                        i64::from(display_id.unwrap_or(1)),
                        resolved_rotation,
                        max_seconds,
                    )
                    .await?;
                {
                    let mut guard = self.state.lock().await;
                    guard.recording_active = st.recording;
                    guard.recording_path = st.output_path.clone();
                }
                if st.recording {
                    self.touch_hid_stream_activity().await;
                }
                let mut val = serde_json::to_value(&st)?;
                if let Some(obj) = val.as_object_mut() {
                    obj.insert("ok".into(), Value::Bool(true));
                    obj.insert("rotation".into(), Value::from(resolved_rotation));
                }
                Ok(val)
            }
            "stop" => {
                let gen_before = self.state.lock().await.hid_stream_activity_gen;
                let st = self.backend.record_stop().await?;
                {
                    let mut guard = self.state.lock().await;
                    guard.recording_active = false;
                    guard.recording_path = None;
                }
                self.mark_hid_stream_slept(gen_before).await;
                if self.trajectory.is_enabled()
                    && let Some(ref rec_path) = st.output_path
                {
                    self.trajectory
                        .stage_file_copy_artifact_async(
                            "recording",
                            "screenrecord",
                            PathBuf::from(rec_path),
                            "mp4",
                            "video/mp4",
                        )
                        .await;
                }
                let mut val = serde_json::to_value(&st)?;
                if let Some(obj) = val.as_object_mut() {
                    obj.insert("ok".into(), Value::Bool(st.error.is_none()));
                }
                Ok(val)
            }
            "status" => {
                let st = self.backend.record_status().await?;
                let mut val = serde_json::to_value(&st)?;
                if let Some(obj) = val.as_object_mut() {
                    obj.insert("ok".into(), Value::Bool(true));
                }
                Ok(val)
            }
            other => Err(CoreError::coded(
                "INVALID_PARAMS",
                format!("unsupported record action {other:?}; expected start, stop, or status"),
            )),
        }
    }

    /// Direct Wi-Fi endpoint connect / list / remove / USB RemotePairing (`pair`).
    pub async fn connect(
        &self,
        action: &str,
        ip: Option<&str>,
        port: Option<u16>,
        udid: Option<&str>,
    ) -> CoreResult<Value> {
        self.connect_with_tailnet(action, ip, port, udid, None)
            .await
    }

    /// Direct Wi-Fi or Tailscale WAN (`--tailnet-ip`) endpoint connect / list / remove / pair.
    pub async fn connect_with_tailnet(
        &self,
        action: &str,
        ip: Option<&str>,
        port: Option<u16>,
        udid: Option<&str>,
        tailnet_ip: Option<&str>,
    ) -> CoreResult<Value> {
        let act_norm = action.trim().to_ascii_lowercase();
        let raw_tailnet = tailnet_ip
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                if matches!(act_norm.as_str(), "tailnet" | "tailnet_plan") {
                    ip.map(str::trim).filter(|s| !s.is_empty())
                } else {
                    None
                }
            });

        if let Some(tn_ip) = raw_tailnet {
            let conn_cfg = ConnectionConfig {
                udid: udid
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string),
                wifi_port: port,
                tailnet_ip: Some(tn_ip.to_string()),
                ..ConnectionConfig::default()
            };
            let target = conn_cfg.resolved_tailnet_target()?.ok_or_else(|| {
                CoreError::coded("INVALID_PARAMS", "tailnet_ip must be non-empty")
            })?;
            let vpn_desc = LoopbackVpnDescriptor::new(
                format!("tailnet-{}", target.ip),
                target.ip,
                target.remote_pairing_port,
                target.lockdown_port,
            )?;
            if act_norm == "tailnet_plan" {
                return Ok(serde_json::json!({
                    "ok": true,
                    "tailnet_target": target,
                    "loopback_vpn": vpn_desc,
                }));
            }
            let host_str = target.ip.to_string();
            let ep = Box::pin(verify_wifi_endpoint(
                &host_str,
                target.remote_pairing_port,
                udid,
            ))
            .await?;
            save_wifi_endpoint(ep.clone())?;
            return Ok(serde_json::json!({
                "ok": true,
                "device": ep,
                "tailnet_target": target,
                "loopback_vpn": vpn_desc,
            }));
        }

        match act_norm.as_str() {
            "list" | "" => {
                let endpoints: Vec<SavedWifiEndpoint> = list_saved_wifi_endpoints();
                Ok(serde_json::json!({ "ok": true, "devices": endpoints }))
            }
            "remove" => {
                let target = udid.ok_or_else(|| {
                    CoreError::coded("INVALID_PARAMS", "udid is required for connect remove")
                })?;
                let removed = remove_wifi_endpoint(target)?;
                Ok(serde_json::json!({ "ok": true, "removed": removed, "udid": target }))
            }
            "pair" | "pair_usb" | "pair-usb" => {
                let (paired_udid, saved_path) = Box::pin(pair_remote_over_usb(udid)).await?;
                Ok(serde_json::json!({
                    "ok": true,
                    "paired": true,
                    "udid": paired_udid,
                    "pairing_file": saved_path.display().to_string(),
                }))
            }
            "connect" => {
                let host = ip.ok_or_else(|| {
                    CoreError::coded("INVALID_PARAMS", "ip is required for connect")
                })?;
                let ep = Box::pin(verify_wifi_endpoint(
                    host,
                    port.unwrap_or(agent_iphone_protocol::DEFAULT_WIFI_PAIRING_PORT),
                    udid,
                ))
                .await?;
                save_wifi_endpoint(ep.clone())?;
                Ok(serde_json::json!({ "ok": true, "device": ep }))
            }
            other => Err(CoreError::coded(
                "INVALID_PARAMS",
                format!(
                    "unsupported connect action {other:?}; expected connect, list, remove, or pair"
                ),
            )),
        }
    }

    /// Local workstation & optional live device readiness diagnostics.
    pub async fn doctor(&self, reset_stream: bool, device_checks: bool) -> CoreResult<Value> {
        let mut checks = BTreeMap::new();
        let tess = detect_tesseract_info(None);
        let vision = detect_vision_info(None);
        let active_engine = active_ocr_engine_name(&tess, &vision);
        let degraded_warning = ocr_degraded_warning(&tess, &vision);
        let mut doctor_warnings: Vec<String> = Vec::new();
        let mut ocr_obj = serde_json::json!({
            "active_engine": active_engine,
            "ocr_engine": vision.ocr_engine,
            "degraded": degraded_warning.is_some(),
            "apple_vision": AppleVisionEngine::new().is_available(),
            "onnx_feature_enabled": vision.onnx_feature_enabled,
            "onnx_models_cached": vision.models_cached,
            "onnx_available": vision.onnx_feature_enabled && vision.models_cached,
            "icon_detector": vision.icon_detector,
            "icon_detector_available": vision.icon_detector_available,
            "cache_dir": vision.cache_dir,
            "tesseract": tess.available,
            "tesseract_languages": tess.languages,
        });
        if let Some(hint) = ocr_unavailable_hint(&tess, &vision)
            && let Some(m) = ocr_obj.as_object_mut()
        {
            doctor_warnings.push(hint.clone());
            m.insert("hint".into(), Value::String(hint));
        }
        if let Some(warn) = degraded_warning
            && let Some(m) = ocr_obj.as_object_mut()
        {
            doctor_warnings.push(warn.clone());
            m.insert("warning".into(), Value::String(warn));
        }
        checks.insert("ocr".to_string(), ocr_obj);

        let aether_slots = agent_iphone_vision::inspect_aether_slots(None, false);
        let primary_cached = aether_slots
            .iter()
            .any(|s| s.slot == "primary" && s.present && s.size_bytes.unwrap_or(0) > 0);
        let omega_cached = aether_slots
            .iter()
            .any(|s| s.slot == "omega" && s.present && s.size_bytes.unwrap_or(0) > 0);
        let aether_auto_routing_ready = primary_cached && omega_cached;
        let active_detector_file = if primary_cached {
            Some(agent_iphone_vision::AETHER_UI_DETECT_FILENAME)
        } else if omega_cached {
            Some(agent_iphone_vision::AETHER_UI_OMEGA_FILENAME)
        } else if vision.icon_detector_available {
            vision.icon_detector.as_deref()
        } else {
            None
        };
        let mut detector_obj = serde_json::json!({
            "active_detector": vision.icon_detector,
            "active_detector_file": active_detector_file,
            "icon_detector_available": vision.icon_detector_available,
            "primary_cached": primary_cached,
            "omega_cached": omega_cached,
            "aether_auto_routing_ready": aether_auto_routing_ready,
            "cache_dir": vision.cache_dir,
            "slots": aether_slots,
        });
        if !aether_auto_routing_ready {
            let hint =
                "Run `agent-iphone models download-aether` to enable dual-slot AetherUI detection."
                    .to_string();
            doctor_warnings.push(hint.clone());
            if let Some(m) = detector_obj.as_object_mut() {
                m.insert("hint".into(), Value::String(hint));
            }
        }
        checks.insert("vision_detector".to_string(), detector_obj);

        let pairing_dirs = inspect_remote_pairing_dirs();
        let pairing_warnings: Vec<String> = pairing_dirs
            .iter()
            .filter_map(|d| d.warning.clone())
            .collect();
        let mut pairings_obj = serde_json::json!({
            "primary_pairing_dir": primary_pairing_dir().display().to_string(),
            "cached_remote_pairings": agent_iphone_protocol::discover_cached_remote_pairings()
                .into_iter()
                .map(|(u, _)| u)
                .collect::<Vec<_>>(),
            "saved_wifi_devices": list_saved_wifi_endpoints(),
            "search_dirs": pairing_dirs,
        });
        if !pairing_warnings.is_empty()
            && let Some(m) = pairings_obj.as_object_mut()
        {
            doctor_warnings.extend(pairing_warnings.iter().cloned());
            m.insert("warnings".into(), serde_json::json!(pairing_warnings));
        }
        checks.insert("pairings".to_string(), pairings_obj);

        let mux = agent_iphone_protocol::muxd::status().await;
        checks.insert(
            "mux".to_string(),
            serde_json::json!({
                "mode": mux.mode,
                "endpoint": mux.endpoint,
                "running": mux.running,
                "usb_pair_record_dir": mux.usb_pair_record_dir,
            }),
        );

        let devices = self.backend.list_devices().await.unwrap_or_default();
        checks.insert("discovered_devices".to_string(), serde_json::json!(devices));
        checks.insert("kill_switch".to_string(), self.kill_switch_status());

        let mut failed_checks: Vec<String> = Vec::new();
        if reset_stream {
            match self.reset_display_stream().await {
                Ok(()) => {
                    checks.insert(
                        "stream_reset".to_string(),
                        serde_json::json!({ "ok": true }),
                    );
                }
                Err(err) => {
                    failed_checks.push("stream_reset".to_string());
                    checks.insert("stream_reset".to_string(), err.to_json_envelope());
                }
            }
        }
        if device_checks {
            self.heal_orphaned_display_stream_if_needed().await;
            match self.backend.status().await {
                Ok(info) => {
                    if let Some(ver) = info.ios_version.as_deref().and_then(IosOsVersion::parse) {
                        let strat = TransportStrategy::select_for_version(ver);
                        if let Ok(sv) = serde_json::to_value(strat) {
                            checks.insert("transport_strategy".to_string(), sv);
                        }
                    }
                    checks.insert("device_status".to_string(), serde_json::to_value(&info)?);
                }
                Err(err) => {
                    failed_checks.push("device_status".to_string());
                    checks.insert("device_status_error".to_string(), err.to_json_envelope());
                }
            }
            match self.backend.preflight().await {
                Ok(Some(preflight)) => {
                    if !preflight.ready {
                        failed_checks.push("preflight".to_string());
                    }
                    checks.insert("preflight".to_string(), serde_json::to_value(&preflight)?);
                }
                Ok(None) => {}
                Err(err) => {
                    failed_checks.push("preflight".to_string());
                    checks.insert("preflight_error".to_string(), err.to_json_envelope());
                }
            }
            checks.insert(
                "tunnel_generation".to_string(),
                serde_json::json!(self.backend.tunnel_generation()),
            );
            match self
                .backend
                .probe_ax_fast(None, Duration::from_secs(3))
                .await
            {
                Ok((seq, screen)) => {
                    checks.insert(
                        "remote_ax".to_string(),
                        serde_json::json!({
                            "ok": true,
                            "seq": seq,
                            "element_count": screen.element_count,
                            "apps": screen.apps,
                        }),
                    );
                }
                Err(err) => {
                    failed_checks.push("remote_ax".to_string());
                    let reported = if is_ax_unavailable_error(&err) {
                        ax_unavailable_hint_error("remote_ax", &err)
                    } else {
                        err
                    };
                    checks.insert("remote_ax".to_string(), reported.to_json_envelope());
                }
            }
        }

        let overall_ok = failed_checks.is_empty();
        let mut resp = serde_json::json!({
            "ok": overall_ok,
            "platform": self.backend.platform(),
            "checks": checks,
        });
        if !failed_checks.is_empty()
            && let Some(obj) = resp.as_object_mut()
        {
            obj.insert("failed_checks".into(), serde_json::json!(failed_checks));
        }
        if !doctor_warnings.is_empty()
            && let Some(obj) = resp.as_object_mut()
        {
            obj.insert("warnings".into(), serde_json::json!(doctor_warnings));
        }
        Ok(resp)
    }

    /// Collect a self-contained, secret-redacted JSON diagnostic report inside the runtime dir.
    pub async fn diagnose(&self, output_path: Option<&str>) -> CoreResult<Value> {
        let path = match output_path {
            Some(raw) => self.confine_host_path_in_runtime_dir(Path::new(raw), false)?,
            None => {
                let default_path = self
                    .runtime_dir
                    .join("diagnostics")
                    .join("diagnose-report.json");
                self.confine_host_path_in_runtime_dir(&default_path, false)?
            }
        };
        let raw_report = Box::pin(self.doctor(false, true)).await?;
        let report = redact_diagnose_value(&raw_report);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let serialized = serde_json::to_string_pretty(&report)?;
        write_0600_bytes(&path, serialized.as_bytes())?;
        if self.trajectory.is_enabled() {
            let lease_snap = self.control_lock.active_lease_snapshot().ok().flatten();
            let halted = self.trajectory_halted_reason();
            self.trajectory.sync_with_lease(lease_snap.as_ref(), halted);
            self.trajectory
                .stage_json_artifact("diagnose", "diagnose_report", &report);
        }
        Ok(serde_json::json!({
            "ok": true,
            "report_path": path,
            "report": report,
            "journal_entries": self.journal.recent(200),
        }))
    }

    async fn preflight_validate_action_before_card_consume(
        &self,
        action: &str,
        req: &PhoneAction,
    ) -> CoreResult<()> {
        match action {
            "open_url" => {
                let url = req
                    .uri
                    .as_deref()
                    .or(req.text.as_deref())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        CoreError::coded(
                            "INVALID_PARAMS",
                            "open_url requires a non-empty `uri` (or `text`) URL.",
                        )
                    })?;
                let _ = validate_url(url)?;
            }
            "install_app" => {
                let _ = req
                    .local_path
                    .as_deref()
                    .or(req.text.as_deref())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        CoreError::coded(
                            "INVALID_PARAMS",
                            "install_app requires a non-empty `local_path` (or `text`).",
                        )
                    })?;
            }
            "uninstall_app" => {
                let _ = req
                    .bundle_id
                    .as_deref()
                    .or(req.text.as_deref())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        CoreError::coded(
                            "INVALID_PARAMS",
                            "uninstall_app requires a non-empty `bundle_id`.",
                        )
                    })?;
            }
            "slider" => {
                let ratio = req
                    .target_ratio
                    .or_else(|| req.text.as_deref().and_then(parse_ax_slider_ratio))
                    .ok_or_else(|| {
                        CoreError::coded(
                            "INVALID_PARAMS",
                            "slider requires `target_ratio` in 0.0..=1.0 (or `text` such as \"75%\")",
                        )
                    })?;
                if !ratio.is_finite() || !(0.0..=1.0).contains(&ratio) {
                    return Err(CoreError::coded(
                        "INVALID_PARAMS",
                        format!("slider target_ratio must be finite in 0.0..=1.0 (got {ratio:?})."),
                    ));
                }
            }
            "set_location" => {
                let (Some(lat), Some(lon)) = (req.latitude, req.longitude) else {
                    return Err(CoreError::coded(
                        "INVALID_PARAMS",
                        "set_location requires both `latitude` and `longitude`.",
                    ));
                };
                crate::backend::validate_coordinates(lat, lon)?;
            }
            "set_appearance" => {
                let _ = req
                    .appearance
                    .as_deref()
                    .or(req.text.as_deref())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        CoreError::coded(
                            "INVALID_PARAMS",
                            "set_appearance requires `appearance` ('light' or 'dark').",
                        )
                    })?;
            }
            "clipboard_get" => {}
            "clipboard_set" => {
                let has_text = req.text.is_some();
                let has_img = req
                    .image_path
                    .as_deref()
                    .or(req.local_path.as_deref())
                    .is_some_and(|s| !s.trim().is_empty());
                if !has_text && !has_img {
                    return Err(CoreError::coded(
                        "INVALID_PARAMS",
                        "clipboard_set requires either `text` or `image_path`.",
                    ));
                }
            }
            "handle_alert" => {}
            "ax_action" => {
                let _ = parse_ax_action_name(
                    req.ax_action
                        .as_deref()
                        .or(req.direction.as_deref())
                        .unwrap_or("activate"),
                )?;
                if req.selector.is_none()
                    && req.element_ref.is_none()
                    && req.label.is_none()
                    && req.identifier.is_none()
                    && req.role.is_none()
                {
                    return Err(CoreError::coded(
                        "INVALID_PARAMS",
                        "ax_action requires `selector`, `ref`, `label`, `identifier`, or `role`.",
                    ));
                }
            }
            "tap" | "double_tap" | "long_press" => {
                if req.x.is_some() && req.y.is_some() {
                    return Ok(());
                }
                if req.selector.is_none()
                    && req.element_ref.is_none()
                    && req.label.is_none()
                    && req.identifier.is_none()
                {
                    return Err(CoreError::coded(
                        "INVALID_PARAMS",
                        "Specify (x, y), selector, ref (@eN), label, or identifier.",
                    ));
                }
                if let Some(ref sel_val) = req.selector {
                    let sel = parse_selector_value(sel_val)?;
                    let (_, screen) = self
                        .read_ax_normalized(None, sel.needs_identifier(), false, false)
                        .await?;
                    if sel.find_in_screen(&screen).is_empty() {
                        return Err(CoreError::coded(
                            "NOT_FOUND",
                            "Target selector did not match any visible element on screen.",
                        ));
                    }
                    return Ok(());
                }
                if let Some(obs) = self.state.lock().await.last_observation.clone()
                    && Self::target_from_elements(&obs.elements, &obs.geometry, req)?.is_some()
                {
                    return Ok(());
                }
                if req.element_ref.is_none() {
                    let fallback_sel = if let Some(id) = req.identifier.as_deref() {
                        Some(Selector {
                            id: Some(TextMatch::exact(id)),
                            role: req.role.clone(),
                            ..Selector::default()
                        })
                    } else if let Some(lbl) = req.label.as_deref() {
                        Some(parse_selector(lbl)?)
                    } else {
                        None
                    };
                    if let Some(sel) = fallback_sel {
                        let (_, screen) = self
                            .read_ax_normalized(None, sel.needs_identifier(), false, false)
                            .await?;
                        if sel.find_in_screen(&screen).is_empty() {
                            return Err(CoreError::coded(
                                "NOT_FOUND",
                                "Could not resolve target label/identifier from latest observation or AX tree.",
                            ));
                        }
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    async fn normalize_ax_screen(&self, screen: &mut AxScreen) {
        if screen.width <= screen.height {
            return;
        }
        let orientation = self
            .state
            .lock()
            .await
            .last_geometry
            .as_ref()
            .map(|g| g.orientation.clone())
            .unwrap_or_else(|| "landscape_left".to_string());
        screen.normalize_orientation_frames(&orientation);
    }

    async fn read_ax_normalized(
        &self,
        max_age: Option<Duration>,
        full: bool,
        include_offscreen: bool,
        raw: bool,
    ) -> CoreResult<(u64, AxScreen)> {
        let (seq, mut screen) = self
            .backend
            .read_ax(max_age, full, include_offscreen, raw)
            .await?;
        self.normalize_ax_screen(&mut screen).await;
        Ok((seq, screen))
    }

    async fn probe_ax_fast_normalized(
        &self,
        max_age: Option<Duration>,
        timeout: Duration,
    ) -> CoreResult<(u64, AxScreen)> {
        let (seq, mut screen) = self.backend.probe_ax_fast(max_age, timeout).await?;
        self.normalize_ax_screen(&mut screen).await;
        Ok((seq, screen))
    }

    pub(crate) async fn ensure_geometry(&self) -> CoreResult<ScreenGeometry> {
        if let Some(g) = self.state.lock().await.last_geometry.clone() {
            return Ok(g);
        }
        let info = self.backend.status().await?;
        let mut w = info.screen_width.unwrap_or(1179);
        let mut h = info.screen_height.unwrap_or(2556);
        let mut orientation = info.orientation.as_canonical_str();
        // On cold daemon starts (especially landscape iPads where lockdown static dimensions
        // report portrait pixels), perform one fast screenshot dimension probe before the first
        // HID touch so portrait/landscape orientation and pixel bounds are synced automatically.
        if !self.backend.is_mock()
            && (info.device_class == DeviceClass::IPad
                || info.screen_width.is_none()
                || info.screen_height.is_none())
            && let Ok(Ok(bytes)) =
                tokio::time::timeout(Duration::from_secs(3), self.backend.screenshot(true)).await
            && let Ok(img) = image::load_from_memory(&bytes)
        {
            let (pw, ph) = (img.width(), img.height());
            if pw > 0 && ph > 0 {
                w = pw;
                h = ph;
                orientation = if pw > ph {
                    if orientation == "landscape_right" {
                        "landscape_right"
                    } else {
                        "landscape_left"
                    }
                } else if orientation == "portrait_upside_down" {
                    "portrait_upside_down"
                } else {
                    "portrait"
                };
            }
        }
        let scale = info
            .scale
            .unwrap_or(if w.min(h) >= 1000 { 3.0 } else { 2.0 });
        let geom = ScreenGeometry::new(w, h, orientation, scale)?;
        self.state.lock().await.last_geometry = Some(geom.clone());
        Ok(geom)
    }

    /// Read the device's general clipboard (read-only: text + UTI metadata + image presence).
    pub async fn clipboard_get(&self) -> CoreResult<Value> {
        let content: ClipboardContent = self.backend.get_clipboard().await?;
        let has_text = content.text.is_some();
        Ok(serde_json::json!({
            "ok": true,
            "text": content.text,
            "has_text": has_text,
            "has_image": content.has_image,
            "image_uti": content.image_uti,
            "image_bytes": content.image_bytes,
            "item_count": content.item_count,
            "utis": content.types,
            "types": content.types,
            "total_bytes": content.total_bytes,
            "change_count": content.change_count,
            "empty": content.empty,
        }))
    }

    /// Write plain UTF-8 text or a local PNG/JPEG image to the device's general clipboard.
    /// Routed through [`Self::act`] so control policy, pause, taint, and control-lock gates apply.
    pub async fn clipboard_set(
        &self,
        text: Option<&str>,
        image_path: Option<&Path>,
        session_key: Option<&str>,
    ) -> CoreResult<Value> {
        self.act(&PhoneAction {
            action: Some("clipboard_set".to_string()),
            text: text.map(ToString::to_string),
            image_path: image_path.map(|p| p.to_string_lossy().into_owned()),
            session_key: session_key.map(ToString::to_string),
            ..PhoneAction::default()
        })
        .await
    }

    /// Inspect whether a system alert, permission dialog, or notification banner is currently active.
    pub async fn alert_status(&self) -> CoreResult<Value> {
        let (_, screen) = self
            .read_ax_normalized(Some(Duration::ZERO), false, false, false)
            .await?;
        let alert = detect_active_alert(&screen);
        Ok(serde_json::json!({
            "ok": true,
            "has_alert": alert.is_some(),
            "active_alert": alert,
        }))
    }

    /// Resolve a bundle ID OR human-friendly display name (e.g. `"Settings"`, `"카카오톡"`,
    /// `"Freeform"`) to `(bundle_id, resolved_display_name_if_mapped)`.
    pub(crate) async fn resolve_app_identifier(
        &self,
        input: &str,
    ) -> CoreResult<(String, Option<String>)> {
        let trimmed = input.trim();
        if trimmed.is_empty() {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                "bundle_id or app name must not be empty.",
            ));
        }
        // Fast path: already looks like a reverse-DNS bundle identifier (e.g. com.apple.Preferences).
        if looks_like_bundle_id(trimmed) {
            return Ok((trimmed.to_string(), None));
        }
        let mut apps = self.backend.list_apps(true, false, None).await?;
        if apps.is_empty() {
            apps = self.backend.list_apps(true, true, None).await?;
        }
        let needle = trimmed.to_ascii_lowercase();

        // 1. Exact bundle_id match (case-insensitive)
        if let Some(app) = apps
            .iter()
            .find(|a| a.bundle_id.trim().to_ascii_lowercase() == needle)
        {
            return Ok((app.bundle_id.clone(), None));
        }
        // 2. Exact display-name match (case-insensitive)
        let exact_names: Vec<&AppInfoEntry> = apps
            .iter()
            .filter(|a| a.name.trim().to_ascii_lowercase() == needle)
            .collect();
        if exact_names.len() == 1 {
            return Ok((
                exact_names[0].bundle_id.clone(),
                Some(exact_names[0].name.clone()),
            ));
        }
        if exact_names.len() > 1 {
            return Err(ambiguous_app_error(trimmed, &exact_names));
        }
        // 3. Prefix display-name match
        let prefix_names: Vec<&AppInfoEntry> = apps
            .iter()
            .filter(|a| a.name.trim().to_ascii_lowercase().starts_with(&needle))
            .collect();
        if prefix_names.len() == 1 {
            return Ok((
                prefix_names[0].bundle_id.clone(),
                Some(prefix_names[0].name.clone()),
            ));
        }
        if prefix_names.len() > 1 {
            return Err(ambiguous_app_error(trimmed, &prefix_names));
        }
        // 4. Substring match on name or bundle_id
        let contains_matches: Vec<&AppInfoEntry> = apps
            .iter()
            .filter(|a| {
                a.name.to_ascii_lowercase().contains(&needle)
                    || a.bundle_id.to_ascii_lowercase().contains(&needle)
            })
            .collect();
        if contains_matches.len() == 1 {
            return Ok((
                contains_matches[0].bundle_id.clone(),
                Some(contains_matches[0].name.clone()),
            ));
        }
        if contains_matches.len() > 1 {
            return Err(ambiguous_app_error(trimmed, &contains_matches));
        }
        Err(CoreError::with_details(
            "APP_NOT_FOUND",
            format!("No installed app matched name or bundle ID {trimmed:?}."),
            Some("Run `agent-iphone apps` to inspect installed app names and bundle IDs.".into()),
            serde_json::json!({ "query": trimmed }),
        ))
    }

    async fn read_post_fill_ax(
        &self,
        deadline: Instant,
        pre_seq: Option<u64>,
        need_full: bool,
    ) -> Option<AxScreen> {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return None;
        }
        if let Ok(Ok((_, scr))) = tokio::time::timeout(
            remaining,
            self.read_ax_normalized(Some(Duration::ZERO), need_full, false, false),
        )
        .await
        {
            return Some(scr);
        }
        // Fallback: if `axauditd` already pushed a post-paste tree during `type_text`
        // and stayed silent on re-subscribe, accept the cached tree if its `seq`
        // advanced beyond `pre_seq` (avoids 15s stall!).
        if let Ok(Ok((cached_seq, cached_scr))) = tokio::time::timeout(
            Duration::from_millis(400),
            self.read_ax_normalized(Some(Duration::from_secs(4)), need_full, false, false),
        )
        .await
            && pre_seq.is_none_or(|ps| cached_seq > ps)
        {
            return Some(cached_scr);
        }
        None
    }

    async fn resolve_ax_element_safely(
        &self,
        sel: &Selector,
        initial_screen: Option<(u64, AxScreen)>,
        need_full: bool,
    ) -> CoreResult<(AxElement, u64, AxScreen, bool)> {
        let (orig_seq, screen) = match initial_screen {
            Some(pair) => pair,
            None => {
                self.read_ax_normalized(Some(Duration::from_millis(1500)), need_full, false, false)
                    .await?
            }
        };
        let orig_el = resolve_one(sel, &screen, true)?.clone();
        if let Some(obstruction) = detect_bottom_chrome_obstruction(&orig_el, &screen) {
            let geom = self.ensure_geometry().await?;
            let mid_x = (screen.width * 0.5).max(1.0);
            let (hx1, hy1) = to_oriented_hid_point(
                mid_x,
                obstruction.scroll_from_y,
                CoordinateSpace::Point,
                Some(&geom),
            )?;
            let (hx2, hy2) = to_oriented_hid_point(
                mid_x,
                obstruction.scroll_to_y,
                CoordinateSpace::Point,
                Some(&geom),
            )?;
            self.backend.drag(hx1, hy1, hx2, hy2, 0.35, 18).await?;
            tokio::time::sleep(Duration::from_millis(220)).await;
            let refreshed = match tokio::time::timeout(
                Duration::from_millis(2500),
                self.read_ax_normalized(Some(Duration::ZERO), need_full, false, false),
            )
            .await
            {
                Ok(Ok(pair)) => Some(pair),
                _ => self
                    .read_ax_normalized(Some(Duration::from_secs(3)), need_full, false, false)
                    .await
                    .ok(),
            };
            if let Some((new_seq, new_scr)) = refreshed
                && let Ok(new_el) = resolve_one(sel, &new_scr, true)
                && new_el.frame.is_some()
            {
                return Ok((new_el.clone(), new_seq, new_scr, true));
            }
        }
        Ok((orig_el, orig_seq, screen, false))
    }

    async fn check_ax_press_effect(
        &self,
        sel: &Selector,
        pre_sig: &str,
        pre_snap: &PrePressTargetSnapshot,
        need_full: bool,
    ) -> Option<bool> {
        let after_scr = match tokio::time::timeout(
            DEFAULT_INPUT_READBACK_TIMEOUT,
            self.read_ax_normalized(Some(Duration::ZERO), need_full, false, false),
        )
        .await
        {
            Ok(Ok((_, scr))) => scr,
            _ => return None,
        };
        if !pre_snap.was_selected
            && let Ok(el) = resolve_one(sel, &after_scr, true)
            && el.selected
        {
            return Some(true);
        }
        // When pressing an explicit modal/popup dismiss button (e.g. "메인 팝업 닫기 버튼"),
        // an unrelated background banner carousel rotating in place can mutate `ax_screen_signature`
        // even though the popup did not close and the dismiss button is still sitting unchanged at
        // the exact same frame. Detect that false positive so retry + HID gate refresh still runs.
        if pre_snap.is_dismiss_target
            && after_scr.element_count.abs_diff(pre_snap.element_count) <= 1
            && let Ok(after_el) = resolve_one(sel, &after_scr, true)
            && pre_snap.still_identical_on_screen(after_el)
        {
            return Some(false);
        }
        Some(ax_screen_signature(&after_scr) != pre_sig)
    }

    /// Refuse pointer/keyboard input while the iPhone is locked.
    ///
    /// Nothing good comes from typing at a lock screen: the passcode keypad is one
    /// stray tap away, and a wrong code sequence burns an attempt. The check is a
    /// single AX read that only ever *denies* when the lock screen is positively
    /// identified, so an unreadable tree cannot block normal work.
    async fn ensure_input_unlocked(
        &self,
        operation: &str,
        allow_while_locked: bool,
    ) -> CoreResult<()> {
        if allow_while_locked {
            return Ok(());
        }
        let locked = match self
            .backend
            .probe_ax_fast(Some(Duration::from_secs(2)), Duration::from_millis(1500))
            .await
        {
            Ok((_, screen)) => classify_lock_from_ax(&screen),
            Err(_) => None,
        };
        if locked != Some(true) {
            return Ok(());
        }
        Err(CoreError::with_hint(
            "DEVICE_LOCKED",
            format!("{operation} refused: the iPhone is showing its lock screen"),
            "Unlock the iPhone (Face ID or passcode) and retry. If you really do mean to \
             interact with the lock screen, pass allow_while_locked (CLI: \
             --allow-while-locked).",
        ))
    }

    /// Answer iOS's "Allow Paste" alert when it is on screen.
    ///
    /// The first paste into an app raises a system alert, and until somebody taps
    /// 허용 nothing reaches the text field -- so `type` used to report success
    /// while the field stayed empty. The detection itself lives in
    /// `agent_iphone_protocol::detect_allow_paste_popup`; this carries it out and
    /// deliberately does nothing when no alert is present.
    async fn settle_paste_permission(&self) -> CoreResult<bool> {
        for attempt in 0..4 {
            let Ok((_, screen)) = self
                .read_ax_normalized(Some(Duration::from_millis(250)), true, false, false)
                .await
            else {
                return Ok(false);
            };
            let Some(popup) = detect_allow_paste_popup(&screen) else {
                if attempt < 3 {
                    tokio::time::sleep(Duration::from_millis(150)).await;
                    continue;
                }
                return Ok(false);
            };
            let Some((px, py)) = popup.tap_point else {
                return Ok(false);
            };
            let geom = self.ensure_geometry().await?;
            let (hx, hy) = to_oriented_hid_point(px, py, CoordinateSpace::Point, Some(&geom))?;
            self.backend
                .tap_with_hold(hx, hy, DEFAULT_TAP_HOLD_SECS)
                .await?;
            tokio::time::sleep(Duration::from_millis(200)).await;
            return Ok(true);
        }
        Ok(false)
    }

    /// Resolve a ref/label/identifier against one capture and convert it to a HID point.
    fn target_from_elements(
        elements: &[UiElement],
        geometry: &ObservationGeometry,
        req: &PhoneAction,
    ) -> CoreResult<Option<(u16, u16, Option<String>)>> {
        let Some(el) = resolve_element_target(
            elements,
            req.element_ref.as_deref(),
            req.label.as_deref(),
            req.identifier.as_deref(),
            req.role.as_deref(),
        ) else {
            return Ok(None);
        };
        let scale = if geometry.width.min(geometry.height) >= 1000 {
            3.0
        } else {
            2.0
        };
        let geom = ScreenGeometry::new(
            geometry.width,
            geometry.height,
            &geometry.orientation,
            scale,
        )?;
        let (hx, hy) = to_oriented_hid_point(
            f64::from(el.center.x),
            f64::from(el.center.y),
            CoordinateSpace::Pixel,
            Some(&geom),
        )?;
        Ok(Some((hx, hy, Some(el.label.clone()))))
    }

    async fn resolve_optional_target(
        &self,
        req: &PhoneAction,
    ) -> CoreResult<Option<(u16, u16, Option<String>)>> {
        Ok(self
            .resolve_optional_target_with_meta(req)
            .await?
            .map(|(hx, hy, lbl, _)| (hx, hy, lbl)))
    }

    async fn resolve_optional_target_with_meta(
        &self,
        req: &PhoneAction,
    ) -> CoreResult<Option<(u16, u16, Option<String>, bool)>> {
        if let (Some(x), Some(y)) = (req.x, req.y) {
            let space = CoordinateSpace::parse(req.coord_space.as_deref().unwrap_or("pixel"))?;
            let geom = if matches!(space, CoordinateSpace::Hid) {
                None
            } else {
                Some(self.ensure_geometry().await?)
            };
            let (hx, hy) = to_oriented_hid_point(x, y, space, geom.as_ref())?;
            let hit_label = {
                let st = self.state.lock().await;
                st.last_observation.as_ref().and_then(|obs| {
                    crate::pilot::hit_test_elements_at_hid_oriented(
                        hx,
                        hy,
                        obs.geometry.width,
                        obs.geometry.height,
                        &obs.geometry.orientation,
                        &obs.elements,
                    )
                })
            };
            return Ok(Some((hx, hy, hit_label, false)));
        }
        if let Some(ref sel_val) = req.selector {
            let sel = parse_selector_value(sel_val)?;
            let need_full = sel.needs_identifier();
            match self.resolve_ax_element_safely(&sel, None, need_full).await {
                Ok((el, _seq, screen, scrolled)) => {
                    let _frame = el.frame.ok_or_else(|| {
                        CoreError::coded("NO_FRAME", "matched AX element has no frame")
                    })?;
                    let (cx, cy) = select_safe_tap_point(&el, &screen);
                    let geom = self.ensure_geometry().await?;
                    let (hx, hy) =
                        to_oriented_hid_point(cx, cy, CoordinateSpace::Point, Some(&geom))?;
                    return Ok(Some((hx, hy, el.label.clone(), scrolled)));
                }
                Err(err) if is_ax_unavailable_error(&err) => {
                    let (hx, hy, label) = self.resolve_selector_via_vision(&sel).await?;
                    return Ok(Some((hx, hy, label, false)));
                }
                Err(err) => return Err(err),
            }
        }
        if req.element_ref.is_some() || req.label.is_some() || req.identifier.is_some() {
            let (last_obs, cached_anchor) = {
                let st = self.state.lock().await;
                let anchor = req
                    .element_ref
                    .as_deref()
                    .and_then(|r| st.last_row_anchors.get(r).cloned());
                (st.last_observation.clone(), anchor)
            };
            // Scroll-surviving RowAnchorRef resolution: if `@eN` was anchored to an AX row and the
            // live AX tree shifted (e.g., after a table/list scroll), follow the row's new frame!
            if let Some(ref anchor) = cached_anchor
                && let Ok((_, live_scr)) = self
                    .backend
                    .probe_ax_fast(Some(Duration::from_millis(500)), Duration::from_millis(600))
                    .await
                && let Some(live_el) = resolve_row_anchor(&live_scr, anchor)
                && let Some(frame) = live_el.frame
            {
                let mut target_frame = frame;
                let mut target_label = live_el.label.clone();
                let mut scrolled = false;
                if let Some(obstruction) = detect_bottom_chrome_obstruction(live_el, &live_scr) {
                    let geom = self.ensure_geometry().await?;
                    let mid_x = (live_scr.width * 0.5).max(1.0);
                    let (hx1, hy1) = to_oriented_hid_point(
                        mid_x,
                        obstruction.scroll_from_y,
                        CoordinateSpace::Point,
                        Some(&geom),
                    )?;
                    let (hx2, hy2) = to_oriented_hid_point(
                        mid_x,
                        obstruction.scroll_to_y,
                        CoordinateSpace::Point,
                        Some(&geom),
                    )?;
                    self.backend.drag(hx1, hy1, hx2, hy2, 0.35, 18).await?;
                    tokio::time::sleep(Duration::from_millis(220)).await;
                    if let Ok((_, post_scr)) = self
                        .backend
                        .read_ax(Some(Duration::ZERO), false, false, false)
                        .await
                        && let Some(post_el) = resolve_row_anchor(&post_scr, anchor)
                        && let Some(pf) = post_el.frame
                    {
                        target_frame = pf;
                        target_label = post_el.label.clone();
                        scrolled = true;
                    }
                }
                let (cx, cy) = target_frame.center();
                let geom = self.ensure_geometry().await?;
                let (hx, hy) = to_oriented_hid_point(cx, cy, CoordinateSpace::Point, Some(&geom))?;
                return Ok(Some((hx, hy, target_label, scrolled)));
            }
            if let Some(obs) = last_obs.as_ref() {
                if let Some((hx, hy, label)) =
                    Self::target_from_elements(&obs.elements, &obs.geometry, req)?
                {
                    return Ok(Some((hx, hy, label, false)));
                }
            }
            // `@eN` numbers the elements of one capture. The CLI is a fresh process
            // every run, so the cached observation is usually gone and a ref the
            // caller just read out of `observe` has to be resolved against a new
            // frame instead of being reported as missing.
            if req.element_ref.is_some() {
                let obs = Box::pin(self.observe(&ObserveOptions {
                    include_image: false,
                    ..ObserveOptions::default()
                }))
                .await?;
                if let Some((hx, hy, label)) =
                    Self::target_from_elements(&obs.elements, &obs.geometry, req)?
                {
                    return Ok(Some((hx, hy, label, false)));
                }
                return Err(CoreError::with_hint(
                    "NOT_FOUND",
                    format!(
                        "element ref `{}` is not on the current screen",
                        req.element_ref.as_deref().unwrap_or_default()
                    ),
                    "Refs belong to one observation. Run `agent-iphone observe` again and use a ref from that output.",
                ));
            }
            // Fallback to live AX lookup by identifier or label (with bottom-chrome protection)
            let fallback_sel = if let Some(id) = req.identifier.as_deref() {
                Some(Selector {
                    id: Some(TextMatch::exact(id)),
                    role: req.role.clone(),
                    ..Selector::default()
                })
            } else if let Some(lbl) = req.label.as_deref() {
                Some(parse_selector(lbl)?)
            } else {
                None
            };
            if let Some(sel) = fallback_sel {
                let need_full = sel.needs_identifier();
                match self.resolve_ax_element_safely(&sel, None, need_full).await {
                    Ok((el, _seq, screen, scrolled)) => {
                        if el.frame.is_some() {
                            let (cx, cy) = select_safe_tap_point(&el, &screen);
                            let geom = self.ensure_geometry().await?;
                            let (hx, hy) =
                                to_oriented_hid_point(cx, cy, CoordinateSpace::Point, Some(&geom))?;
                            return Ok(Some((hx, hy, el.label.clone(), scrolled)));
                        }
                    }
                    Err(err) if is_ax_unavailable_error(&err) => {
                        let (hx, hy, label) = self.resolve_selector_via_vision(&sel).await?;
                        return Ok(Some((hx, hy, label, false)));
                    }
                    Err(err) => return Err(err),
                }
            }
            return Err(CoreError::coded(
                "NOT_FOUND",
                "Could not resolve target ref/label/identifier from latest observation or AX tree.",
            ));
        }
        Ok(None)
    }

    async fn resolve_selector_via_vision(
        &self,
        sel: &Selector,
    ) -> CoreResult<(u16, u16, Option<String>)> {
        let cached_obs = {
            let st = self.state.lock().await;
            st.last_observation.clone()
        };
        if let Some(ref obs) = cached_obs
            && !obs.elements.is_empty()
        {
            let vision_screen = vision_elements_to_ax_screen(&obs.elements, &obs.geometry);
            if let Ok(el) = resolve_one(sel, &vision_screen, true)
                && let Some(frame) = el.frame
            {
                return Self::vision_frame_to_hid(frame, el.label.clone(), &obs.geometry);
            }
        }
        let fallback_mode = if sel.role.is_none() { "ocr" } else { "vision" };
        let obs = Box::pin(self.observe(&ObserveOptions {
            elements_mode: Some(fallback_mode.to_string()),
            include_image: false,
            skip_icon_detector: sel.role.is_none(),
            ..ObserveOptions::default()
        }))
        .await?;
        let vision_screen = vision_elements_to_ax_screen(&obs.elements, &obs.geometry);
        let el = resolve_one(sel, &vision_screen, true)?;
        let frame = el
            .frame
            .ok_or_else(|| CoreError::coded("NO_FRAME", "matched vision element has no frame"))?;
        Self::vision_frame_to_hid(frame, el.label.clone(), &obs.geometry)
    }

    fn vision_frame_to_hid(
        frame: agent_iphone_protocol::AxRect,
        label: Option<String>,
        geometry: &ObservationGeometry,
    ) -> CoreResult<(u16, u16, Option<String>)> {
        let (cx, cy) = frame.center();
        let scale = if geometry.width.min(geometry.height) >= 1000 {
            3.0
        } else {
            2.0
        };
        let geom = ScreenGeometry::new(
            geometry.width,
            geometry.height,
            &geometry.orientation,
            scale,
        )?;
        let (hx, hy) = to_oriented_hid_point(cx, cy, CoordinateSpace::Pixel, Some(&geom))?;
        Ok((hx, hy, label))
    }

    async fn resolve_required_target_with_meta(
        &self,
        req: &PhoneAction,
    ) -> CoreResult<(u16, u16, Option<String>, bool)> {
        self.resolve_optional_target_with_meta(req)
            .await?
            .ok_or_else(|| {
                CoreError::coded(
                    "INVALID_PARAMS",
                    "Specify (x, y), selector, ref (@eN), label, or identifier.",
                )
            })
    }

    async fn resolve_scroll_coords(&self, req: &PhoneAction) -> CoreResult<(u16, u16, u16, u16)> {
        if let (Some(x1), Some(y1), Some(x2), Some(y2)) = (req.x, req.y, req.x2, req.y2) {
            let space = CoordinateSpace::parse(req.coord_space.as_deref().unwrap_or("pixel"))?;
            let geom = if matches!(space, CoordinateSpace::Hid) {
                None
            } else {
                Some(self.ensure_geometry().await?)
            };
            let (hx1, hy1) = to_oriented_hid_point(x1, y1, space, geom.as_ref())?;
            let (hx2, hy2) = to_oriented_hid_point(x2, y2, space, geom.as_ref())?;
            return Ok((hx1, hy1, hx2, hy2));
        }
        // Viewport/content scroll semantics:
        // `scroll(direction="down")` reveals content below -> finger drags UP (0.72 -> 0.24),
        // starting cleanly above the iOS 27 bottom floating search bar / tab bar.
        let dir = req
            .direction
            .as_deref()
            .unwrap_or("down")
            .trim()
            .to_ascii_lowercase();
        let (nx1, ny1, nx2, ny2) = scroll_direction_to_norm_drag(&dir)?;
        let geom = self.ensure_geometry().await.ok();
        let (hx1, hy1) =
            to_oriented_hid_point(nx1, ny1, CoordinateSpace::Normalized, geom.as_ref())?;
        let (hx2, hy2) =
            to_oriented_hid_point(nx2, ny2, CoordinateSpace::Normalized, geom.as_ref())?;
        Ok((hx1, hy1, hx2, hy2))
    }

    async fn resolve_swipe_coords(&self, req: &PhoneAction) -> CoreResult<(u16, u16, u16, u16)> {
        if let (Some(x1), Some(y1), Some(x2), Some(y2)) = (req.x, req.y, req.x2, req.y2) {
            let space = CoordinateSpace::parse(req.coord_space.as_deref().unwrap_or("pixel"))?;
            let geom = if matches!(space, CoordinateSpace::Hid) {
                None
            } else {
                Some(self.ensure_geometry().await?)
            };
            let (hx1, hy1) = to_oriented_hid_point(x1, y1, space, geom.as_ref())?;
            let (hx2, hy2) = to_oriented_hid_point(x2, y2, space, geom.as_ref())?;
            return Ok((hx1, hy1, hx2, hy2));
        }
        let dir = req
            .direction
            .as_deref()
            .unwrap_or("up")
            .trim()
            .to_ascii_lowercase();
        let (nx1, ny1, nx2, ny2) = match dir.as_str() {
            "up" => (0.5, 0.72, 0.5, 0.25),
            "down" => (0.5, 0.25, 0.5, 0.72),
            "left" => (0.82, 0.5, 0.18, 0.5),
            "right" => (0.18, 0.5, 0.82, 0.5),
            "back" => (0.02, 0.5, 0.75, 0.5),
            "home_bar" => (0.5, 0.99, 0.5, 0.55),
            other => {
                return Err(CoreError::coded(
                    "INVALID_PARAMS",
                    format!("unsupported swipe direction {other:?}"),
                ));
            }
        };
        let geom = self.ensure_geometry().await.ok();
        let (hx1, hy1) =
            to_oriented_hid_point(nx1, ny1, CoordinateSpace::Normalized, geom.as_ref())?;
        let (hx2, hy2) =
            to_oriented_hid_point(nx2, ny2, CoordinateSpace::Normalized, geom.as_ref())?;
        Ok((hx1, hy1, hx2, hy2))
    }

    async fn maybe_dismiss_banner(&self, wait_timeout_s: f64) -> CoreResult<()> {
        let png = self.capture_fast_screenshot(true).await?;
        let det = detect_top_push_banner(&decode_rgb(&png)?, None);
        if !det.detected {
            return Ok(());
        }
        let (fx, fy) = agent_iphone_vision::BANNER_DISMISS_FROM_NORM;
        let (tx, ty) = agent_iphone_vision::BANNER_DISMISS_TO_NORM;
        let geom = self.ensure_geometry().await.ok();
        let (hx1, hy1) = to_oriented_hid_point(fx, fy, CoordinateSpace::Normalized, geom.as_ref())?;
        let (hx2, hy2) = to_oriented_hid_point(tx, ty, CoordinateSpace::Normalized, geom.as_ref())?;
        self.backend.drag(hx1, hy1, hx2, hy2, 0.2, 10).await?;
        let deadline = Instant::now() + Duration::from_secs_f64(wait_timeout_s.max(0.2));
        while Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(150)).await;
            let cur = self.capture_fast_screenshot(true).await?;
            if !detect_top_push_banner(&decode_rgb(&cur)?, None).detected {
                break;
            }
        }
        Ok(())
    }
}

/// Safe clearance above bottom floating chrome (e.g. iOS 27 Liquid Glass search bar at `y=786`)
/// so taps on adjacent rows (`y=733..782`) are not swallowed by the floating bar's hit area.
pub const SAFE_BOTTOM_CHROME_MARGIN_PT: f64 = 56.0;

#[derive(Debug, Clone, PartialEq)]
pub struct BottomChromeObstruction {
    pub chrome_top_y: f64,
    pub target_center_y: f64,
    pub scroll_from_y: f64,
    pub scroll_to_y: f64,
}

fn is_bottom_chrome_element(el: &AxElement) -> bool {
    matches!(el.role.as_str(), "search_field" | "tab_bar" | "tab")
        || el
            .traits
            .iter()
            .any(|t| matches!(t.as_str(), "search_field" | "tab_bar" | "tab_button"))
}

/// Detect whether `target` sits inside or immediately adjacent to a bottom floating search bar or
/// tab bar (e.g. iOS 27 Settings rows at `y=733..782` above a floating search bar at `y=786`).
///
/// Never triggers when `target` itself is a bottom chrome control (`search_field`, `tab`,
/// `tab_bar`, `key`).
pub fn detect_bottom_chrome_obstruction(
    target: &AxElement,
    screen: &AxScreen,
) -> Option<BottomChromeObstruction> {
    if screen.height <= 0.0 || screen.width <= 0.0 {
        return None;
    }
    if is_bottom_chrome_element(target)
        || matches!(target.role.as_str(), "key" | "keyboard")
        || target.traits.iter().any(|t| t == "keyboard_key")
    {
        return None;
    }
    let t_frame = target.frame?;
    let (_, t_cy) = t_frame.center();
    let t_bottom = t_frame.y + t_frame.h;
    let t_right = t_frame.x + t_frame.w;

    let min_chrome_y = screen.height * 0.72;
    let mut chrome_top_y: Option<f64> = None;
    for candidate in &screen.elements {
        if candidate.id == target.id || !is_bottom_chrome_element(candidate) {
            continue;
        }
        let Some(c_frame) = candidate.frame else {
            continue;
        };
        if c_frame.w <= 0.0 || c_frame.h <= 0.0 || c_frame.y < min_chrome_y {
            continue;
        }
        let c_right = c_frame.x + c_frame.w;
        let horiz_overlap = t_frame.x < c_right && t_right > c_frame.x;
        let wide_bottom_bar = c_frame.w >= screen.width * 0.35;
        if !(horiz_overlap || wide_bottom_bar) {
            continue;
        }
        chrome_top_y = Some(match chrome_top_y {
            Some(cur) => cur.min(c_frame.y),
            None => c_frame.y,
        });
    }

    let chrome_y = chrome_top_y?;
    if t_cy < chrome_y - SAFE_BOTTOM_CHROME_MARGIN_PT && t_bottom <= chrome_y - 12.0 {
        return None;
    }

    let desired_y = screen.height * 0.48;
    let shift = (t_cy - desired_y).clamp(120.0, screen.height * 0.36);
    let scroll_from_y = (chrome_y - 70.0).clamp(screen.height * 0.45, screen.height * 0.72);
    let scroll_to_y = (scroll_from_y - shift).max(screen.height * 0.18);
    if (scroll_from_y - scroll_to_y).abs() < 40.0 {
        return None;
    }

    Some(BottomChromeObstruction {
        chrome_top_y: chrome_y,
        target_center_y: t_cy,
        scroll_from_y,
        scroll_to_y,
    })
}

/// Non-occluding iOS `UIScrollView` scroll-bar indicator slider emitted inside system alerts
/// and scroll views on iOS 26/27 in English and Korean (`#6586`).
///
/// Exempted from tap occlusion/cover checks so scroll indicators never block tapping content.
pub fn is_scroll_bar_indicator(el: &AxElement) -> bool {
    let role = el.role.trim().to_ascii_lowercase();
    if role.contains("secure") || el.traits.iter().any(|t| t == "secure_text") {
        return false;
    }
    let is_slider_like = matches!(role.as_str(), "slider" | "adjustable")
        || el.traits.iter().any(|t| t == "adjustable");
    if !is_slider_like {
        return false;
    }
    let Some(label) = el.label.as_deref().map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    let lower = label.to_ascii_lowercase();
    lower.starts_with("vertical scroll bar")
        || lower.starts_with("horizontal scroll bar")
        || label.starts_with("세로 스크롤 막대")
        || label.starts_with("가로 스크롤 막대")
}

/// Choose a safe, unobstructed tap point inside `target.frame` (in logical points).
///
/// 1. Clamps partially off-screen frames to the visible viewport `[0, screen.width] x [0, screen.height]`.
/// 2. Tests candidate inset points `[center, left-25%, right-75%, top-25%, bottom-75%]` and
///    returns the first point not covered by a smaller interactive/floating sibling overlay.
/// 3. Exempts non-occluding iOS 26/27 EN+KR scroll-bar indicator sliders (`#6586`).
pub fn select_safe_tap_point(target: &AxElement, screen: &AxScreen) -> (f64, f64) {
    let Some(frame) = target.frame else {
        return (screen.width * 0.5, screen.height * 0.5);
    };
    let sw = screen.width.max(1.0);
    let sh = screen.height.max(1.0);
    let x1 = frame.x.clamp(0.0, sw);
    let y1 = frame.y.clamp(0.0, sh);
    let x2 = (frame.x + frame.w).clamp(0.0, sw);
    let y2 = (frame.y + frame.h).clamp(0.0, sh);
    if x2 <= x1 || y2 <= y1 {
        return frame.center();
    }
    let w = x2 - x1;
    let h = y2 - y1;
    let target_area = (frame.w * frame.h).max(1.0);

    let candidates = [
        (x1 + w * 0.50, y1 + h * 0.50),
        (x1 + w * 0.25, y1 + h * 0.50),
        (x1 + w * 0.75, y1 + h * 0.50),
        (x1 + w * 0.50, y1 + h * 0.25),
        (x1 + w * 0.50, y1 + h * 0.75),
    ];

    let is_occluded = |px: f64, py: f64| -> bool {
        screen.elements.iter().any(|other| {
            if other.id == target.id
                || !other.on_screen
                || !other.enabled
                || is_scroll_bar_indicator(other)
            {
                return false;
            }
            let Some(of) = other.frame else {
                return false;
            };
            let o_area = of.w * of.h;
            // Only consider smaller/sibling interactive or floating overlays (never parent wrappers)
            if o_area <= 0.0 || o_area >= target_area * 0.85 {
                return false;
            }
            let role = other.role.to_ascii_lowercase();
            let interactive_or_overlay = matches!(
                role.as_str(),
                "button"
                    | "tab"
                    | "tab_bar"
                    | "link"
                    | "search_field"
                    | "switch"
                    | "alert"
                    | "slider"
                    | "adjustable"
            );
            if !interactive_or_overlay {
                return false;
            }
            px >= of.x && px <= of.x + of.w && py >= of.y && py <= of.y + of.h
        })
    };

    for (cx, cy) in candidates {
        if !is_occluded(cx, cy) {
            return (cx, cy);
        }
    }
    candidates[0]
}

fn is_inline_fill_hazard(
    target: &AxElement,
    target_frame: &agent_iphone_protocol::AxRect,
    other: &AxElement,
) -> bool {
    if other.id == target.id || !other.on_screen || is_scroll_bar_indicator(other) {
        return false;
    }
    let Some(of) = other.frame else {
        return false;
    };
    let o_area = of.area();
    let target_area = target_frame.area().max(1.0);
    if o_area <= 0.0 || o_area >= target_area * 0.85 {
        return false;
    }
    let Some(inter) = target_frame.intersection(&of) else {
        return false;
    };
    let overlap_ratio = inter.area() / o_area;
    let is_direct_child = other.parent.as_deref() == Some(target.id.as_str());
    if !is_direct_child && overlap_ratio < 0.35 {
        return false;
    }
    let role = other.role.trim().to_ascii_lowercase();
    if matches!(
        role.as_str(),
        "button"
            | "image"
            | "icon"
            | "link"
            | "switch"
            | "checkbox"
            | "tab"
            | "alert"
            | "slider"
            | "adjustable"
            | "cell"
    ) || role.contains("chip")
        || role.contains("token")
        || role.contains("attachment")
    {
        return true;
    }
    // Embedded attachment pill / recipient token often reports as a compact `other`/`text`
    // element occupying part of the composer box while leaving room to type next to it.
    matches!(role.as_str(), "other" | "text" | "static_text")
        && of.w < target_frame.w * 0.72
        && of.h <= target_frame.h * 0.98
}

/// Choose a focus-tap point for `fill` (`FillText`) biased away from inline child controls
/// (clear `×`, mic, camera, emoji, send buttons) and embedded attachment chips/tokens (`#6590`).
///
/// Finds the widest unobstructed horizontal text-entry span inside the visible portion of
/// `target.frame` (preferring maximum clearance from inline hazards) and falls back to
/// [`select_safe_tap_point`] when no inline hazards overlap the field.
pub fn select_fill_focus_tap_point(target: &AxElement, screen: &AxScreen) -> (f64, f64) {
    let Some(frame) = target.frame else {
        return select_safe_tap_point(target, screen);
    };
    let sw = screen.width.max(1.0);
    let sh = screen.height.max(1.0);
    let x1 = frame.x.clamp(0.0, sw);
    let y1 = frame.y.clamp(0.0, sh);
    let x2 = (frame.x + frame.w).clamp(0.0, sw);
    let y2 = (frame.y + frame.h).clamp(0.0, sh);
    if x2 <= x1 || y2 <= y1 {
        return select_safe_tap_point(target, screen);
    }

    let hazards: Vec<agent_iphone_protocol::AxRect> = screen
        .elements
        .iter()
        .filter(|other| is_inline_fill_hazard(target, &frame, other))
        .filter_map(|other| other.frame)
        .collect();
    if hazards.is_empty() {
        return select_safe_tap_point(target, screen);
    }

    let w = x2 - x1;
    let h = y2 - y1;
    let inset_x = (w * 0.06).clamp(2.0, 10.0).min(w * 0.25);
    let row_ratios = [0.50, 0.30, 0.70, 0.20, 0.80];
    let pad = 3.0_f64;

    let min_clearance = |px: f64, py: f64| -> f64 {
        hazards
            .iter()
            .map(|r| {
                let dx = if px < r.x {
                    r.x - px
                } else if px > r.x + r.w {
                    px - (r.x + r.w)
                } else {
                    0.0
                };
                let dy = if py < r.y {
                    r.y - py
                } else if py > r.y + r.h {
                    py - (r.y + r.h)
                } else {
                    0.0
                };
                (dx * dx + dy * dy).sqrt()
            })
            .fold(f64::INFINITY, f64::min)
    };

    let mut best_point: Option<((f64, f64), f64, f64)> = None; // ((x, y), span_width, clearance)
    for &ry in &row_ratios {
        let py = y1 + h * ry;
        let mut blocked: Vec<(f64, f64)> = hazards
            .iter()
            .filter(|r| py >= r.y - pad && py <= r.y + r.h + pad)
            .map(|r| ((r.x - pad).max(x1), (r.x + r.w + pad).min(x2)))
            .filter(|(a, b)| b > a)
            .collect();
        blocked.sort_by(|a, b| a.0.total_cmp(&b.0));

        // Merge overlapping blocked intervals along this scanline.
        let mut merged: Vec<(f64, f64)> = Vec::new();
        for (a, b) in blocked {
            if let Some(last) = merged.last_mut()
                && a <= last.1
            {
                last.1 = last.1.max(b);
            } else {
                merged.push((a, b));
            }
        }

        // Extract clear horizontal intervals inside `[x1 + inset_x, x2 - inset_x]`.
        let lo = x1 + inset_x;
        let hi = x2 - inset_x;
        let mut cursor = lo;
        let mut spans: Vec<(f64, f64)> = Vec::new();
        for (ba, bb) in merged {
            if ba > cursor {
                spans.push((cursor, ba.min(hi)));
            }
            cursor = cursor.max(bb);
            if cursor >= hi {
                break;
            }
        }
        if cursor < hi {
            spans.push((cursor, hi));
        }

        for (sa, sb) in spans {
            let span_w = sb - sa;
            if span_w < 4.0 {
                continue;
            }
            let px = (sa + sb) * 0.5;
            let clearance = min_clearance(px, py);
            // Slight preference for vertical midline (`ry == 0.50`) via effective score.
            let midline_bonus = 1.0 - (ry - 0.50).abs() * 0.4;
            let score = span_w * midline_bonus;
            let is_better = match best_point {
                None => true,
                Some((_, best_score, best_clear)) => {
                    score > best_score + 2.0
                        || ((score - best_score).abs() <= 2.0 && clearance > best_clear)
                }
            };
            if is_better {
                best_point = Some(((px, py), score, clearance));
            }
        }
    }

    if let Some((pt, _, _)) = best_point {
        return pt;
    }
    select_safe_tap_point(target, screen)
}

fn scroll_anchor_snapshot(screen: &AxScreen) -> Vec<(String, i32, i32)> {
    let mut anchors = Vec::new();
    for el in &screen.elements {
        if !el.on_screen {
            continue;
        }
        let Some(f) = el.frame else {
            continue;
        };
        let key = el
            .identifier
            .as_deref()
            .or(el.label.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if let Some(k) = key {
            anchors.push((
                format!("{}:{k}", el.role),
                (f.x / 4.0).round() as i32,
                (f.y / 4.0).round() as i32,
            ));
            if anchors.len() >= 48 {
                break;
            }
        }
    }
    anchors
}

fn scroll_did_progress(prev: &[(String, i32, i32)], curr: &[(String, i32, i32)]) -> bool {
    if prev.is_empty() || curr.is_empty() {
        return true;
    }
    prev != curr
}

/// How long to hold a hardware button, in milliseconds.
///
/// `hold` is an optional override in seconds. Without one the button's own
/// default applies, because the side button is dropped by iOS below ~300 ms
/// while Home and volume register at 60 ms.
fn resolve_button_hold_ms(hold: Option<f64>, button: HardwareButton) -> CoreResult<u64> {
    let Some(secs) = hold else {
        return Ok(button.default_press_ms());
    };
    if !secs.is_finite() || secs <= 0.0 {
        return Err(CoreError::with_hint(
            "INVALID_PARAMS",
            format!("hold must be a positive number of seconds, got {secs}"),
            "Use `--hold 0.4` for the side button; Home and volume work at the default.",
        ));
    }
    Ok((secs * 1000.0).round().clamp(10.0, 5_000.0) as u64)
}

fn resolve_tap_hold_secs(hold: Option<f64>) -> CoreResult<f64> {
    match hold {
        None => Ok(DEFAULT_TAP_HOLD_SECS),
        Some(v) if !v.is_finite() || v <= 0.0 || v > MAX_TAP_HOLD_SECS => Err(CoreError::coded(
            "INVALID_PARAMS",
            format!("hold must be a finite number in (0, {MAX_TAP_HOLD_SECS}], got {v}"),
        )),
        Some(v) => Ok(sanitize_tap_hold_secs(Some(v))),
    }
}

fn scroll_direction_to_norm_drag(dir: &str) -> CoreResult<(f64, f64, f64, f64)> {
    match dir {
        "down" => Ok((0.5, 0.72, 0.5, 0.24)),
        "up" => Ok((0.5, 0.24, 0.5, 0.72)),
        "right" => Ok((0.80, 0.5, 0.20, 0.5)),
        "left" => Ok((0.20, 0.5, 0.80, 0.5)),
        other => Err(CoreError::coded(
            "INVALID_PARAMS",
            format!("unsupported scroll direction {other:?}; expected down, up, left, or right"),
        )),
    }
}

fn is_editable_role(role: &str) -> bool {
    matches!(role, "search_field" | "text_field" | "secure_text_field")
}

fn roles_compatible_for_fill(pre_role: &str, post_role: &str) -> bool {
    pre_role == post_role || (is_editable_role(pre_role) && is_editable_role(post_role))
}

#[derive(Debug, Default, Clone)]
pub struct FillTargetMeta {
    pub identifier: Option<String>,
    pub role: Option<String>,
    pub label: Option<String>,
    pub is_secure: bool,
    pub value_before: Option<String>,
}

impl FillTargetMeta {
    fn from_element(el: &AxElement) -> Self {
        let is_secure = el.role.to_ascii_lowercase().contains("secure");
        Self {
            identifier: el.identifier.clone(),
            role: Some(el.role.clone()),
            label: el.label.clone(),
            is_secure,
            value_before: Some(el.value.clone().unwrap_or_default()),
        }
    }
}

fn is_editing_element(el: &AxElement) -> bool {
    el.focused || el.traits.iter().any(|t| t == "editing")
}

fn extract_element_input_value(el: &AxElement, pre_label: Option<&str>) -> String {
    if let Some(ref v) = el.value
        && !v.is_empty()
    {
        return v.clone();
    }
    if el.value.is_none()
        && let Some(ref lbl) = el.label
        && !lbl.is_empty()
        && pre_label != Some(lbl.as_str())
    {
        return lbl.clone();
    }
    el.value.clone().unwrap_or_default()
}

/// Locate the filled text/search field in the post-input AX tree even when tapping relocated it
/// (e.g. iOS 27 bottom floating search bar jumping from `y=786` to `y=479` above the keyboard)
/// or changed its role/label upon entering editing mode.
pub fn resolve_post_fill_value(
    after_scr: &AxScreen,
    pre: &FillTargetMeta,
    selector: Option<&Selector>,
    typed_text: &str,
) -> Option<String> {
    let pick_best = |mut candidates: Vec<&AxElement>| -> Option<String> {
        if candidates.is_empty() {
            return None;
        }
        candidates.sort_by_key(|e| {
            (
                !is_editing_element(e),
                !is_editable_role(&e.role),
                e.value.as_deref().unwrap_or("").is_empty(),
            )
        });
        Some(extract_element_input_value(
            candidates[0],
            pre.label.as_deref(),
        ))
    };

    // 1. Stable accessibility identifier match
    if let Some(ref id) = pre.identifier {
        let by_id: Vec<&AxElement> = after_scr
            .elements
            .iter()
            .filter(|e| e.identifier.as_deref() == Some(id.as_str()))
            .collect();
        if let Some(val) = pick_best(by_id) {
            return Some(val);
        }
    }

    // 2. Compatible role + matching label
    if pre.label.is_some() {
        let by_role_label: Vec<&AxElement> = after_scr
            .elements
            .iter()
            .filter(|e| {
                pre.role
                    .as_deref()
                    .is_none_or(|r| roles_compatible_for_fill(r, &e.role))
                    && pre.label.as_deref().is_some_and(|l| {
                        e.label.as_deref() == Some(l)
                            || e.label
                                .as_deref()
                                .and_then(|s| s.split_once(", ").map(|(head, _)| head))
                                == Some(l)
                    })
            })
            .collect();
        if let Some(val) = pick_best(by_role_label) {
            return Some(val);
        }
    }

    // 3. Re-evaluate the original selector on the post-fill AX tree
    if let Some(sel) = selector {
        let matched = sel.find_in_screen(after_scr);
        if let Some(val) = pick_best(matched) {
            return Some(val);
        }
    }

    // 4. Focused / actively editing editable element (handles iOS search bar relocation + label change)
    let editing_fields: Vec<&AxElement> = after_scr
        .elements
        .iter()
        .filter(|e| is_editable_role(&e.role) && is_editing_element(e))
        .collect();
    if let Some(val) = pick_best(editing_fields) {
        return Some(val);
    }

    // 5. Fallback to editable fields when target was editable (or selector had no strict non-editable role)
    let target_was_editable = pre.role.as_deref().is_none_or(is_editable_role);
    if target_was_editable {
        let editable: Vec<&AxElement> = after_scr
            .elements
            .iter()
            .filter(|e| is_editable_role(&e.role))
            .collect();
        if editable.len() == 1 {
            return Some(extract_element_input_value(
                editable[0],
                pre.label.as_deref(),
            ));
        }
        let target_norm = normalize_formatted_value(typed_text);
        if !target_norm.is_empty() {
            if let Some(found) = editable.iter().find(|e| {
                let v = extract_element_input_value(e, pre.label.as_deref());
                v == typed_text
                    || normalize_formatted_value(&v) == target_norm
                    || (!typed_text.is_empty() && v.contains(typed_text))
            }) {
                return Some(extract_element_input_value(found, pre.label.as_deref()));
            }
        }
    }

    None
}

fn ax_screen_signature(screen: &AxScreen) -> String {
    let apps: Vec<(&str, i64)> = screen
        .apps
        .iter()
        .map(|a| (a.name.as_deref().unwrap_or(""), a.pid))
        .collect();
    let elems: Vec<_> = screen
        .elements
        .iter()
        .take(48)
        .map(|e| {
            (
                e.role.as_str(),
                e.label.as_deref(),
                e.value.as_deref(),
                e.selected,
                e.focused,
            )
        })
        .collect();
    format!("{}:{apps:?}:{elems:?}", screen.element_count)
}

#[derive(Debug, Clone)]
struct PrePressTargetSnapshot {
    label: Option<String>,
    value: Option<String>,
    frame: Option<agent_iphone_protocol::AxRect>,
    enabled: bool,
    was_selected: bool,
    element_count: usize,
    is_dismiss_target: bool,
}

impl PrePressTargetSnapshot {
    fn from_element(el: &AxElement, screen: &AxScreen, display_label: &str) -> Self {
        let is_dismiss_target = is_dismiss_target_label(el.label.as_deref())
            || is_dismiss_target_label(el.identifier.as_deref())
            || is_dismiss_target_label(Some(display_label));
        Self {
            label: el.label.clone(),
            value: el.value.clone(),
            frame: el.frame,
            enabled: el.enabled,
            was_selected: el.selected,
            element_count: screen.element_count,
            is_dismiss_target,
        }
    }

    fn still_identical_on_screen(&self, after: &AxElement) -> bool {
        if !after.on_screen
            || after.enabled != self.enabled
            || after.selected != self.was_selected
            || after.label != self.label
            || after.value != self.value
        {
            return false;
        }
        match (self.frame, after.frame) {
            (Some(a), Some(b)) => {
                (a.x - b.x).abs() <= 2.0
                    && (a.y - b.y).abs() <= 2.0
                    && (a.w - b.w).abs() <= 2.0
                    && (a.h - b.h).abs() <= 2.0
            }
            _ => false,
        }
    }
}

fn is_dismiss_target_label(raw: Option<&str>) -> bool {
    let Some(text) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    let lower = text.to_ascii_lowercase();
    lower.contains("닫기")
        || lower.contains("오늘 하루")
        || lower.contains("다시 보지 않기")
        || lower.contains("그만 보기")
        || lower.contains("dismiss")
        || lower == "close"
        || lower.contains("close button")
        || lower.contains("close popup")
        || lower.contains("popup close")
}

fn parse_ax_press_targets(req: &PhoneAction) -> CoreResult<Vec<(String, Selector)>> {
    let mut out = Vec::new();
    if let Some(ref ls) = req.labels
        && !ls.is_empty()
    {
        for raw in ls {
            let mut sel = if req.exact {
                Selector {
                    label: Some(TextMatch::exact(raw)),
                    ..Default::default()
                }
            } else {
                parse_selector(raw)?
            };
            if sel.role.is_none()
                && let Some(ref r) = req.role
            {
                sel.role = Some(r.trim().to_ascii_lowercase());
            }
            out.push((raw.clone(), sel));
        }
        return Ok(out);
    }

    if let Some(ref sel_val) = req.selector {
        match sel_val {
            Value::Array(items) if !items.is_empty() => {
                for item in items {
                    let sel = parse_selector_value(item)?;
                    out.push((sel.describe(), sel));
                }
                return Ok(out);
            }
            _ => {
                let sel = parse_selector_value(sel_val)?;
                out.push((sel.describe(), sel));
                return Ok(out);
            }
        }
    }

    if let Some(ref lbl) = req.label {
        let mut sel = if req.exact {
            Selector {
                label: Some(TextMatch::exact(lbl)),
                ..Default::default()
            }
        } else {
            parse_selector(lbl)?
        };
        if sel.role.is_none()
            && let Some(ref r) = req.role
        {
            sel.role = Some(r.trim().to_ascii_lowercase());
        }
        if sel.id.is_none()
            && let Some(ref id) = req.identifier
        {
            sel.id = Some(TextMatch::exact(id));
        }
        out.push((lbl.clone(), sel));
        return Ok(out);
    }

    if let Some(ref id) = req.identifier {
        let mut sel = Selector {
            id: Some(TextMatch::exact(id)),
            ..Default::default()
        };
        if let Some(ref r) = req.role {
            sel.role = Some(r.trim().to_ascii_lowercase());
        }
        out.push((id.clone(), sel));
        return Ok(out);
    }

    Err(CoreError::coded(
        "INVALID_PARAMS",
        "ax_press requires `selector`, `label`, `labels`, or `identifier`",
    ))
}

fn resolve_runtime_output_path(
    raw_output: Option<&str>,
    target_dir: &Path,
    fallback_name: &str,
) -> (PathBuf, Option<String>) {
    let Some(raw) = raw_output.map(str::trim).filter(|s| !s.is_empty()) else {
        return (target_dir.join(fallback_name), None);
    };
    // Handle both POSIX `/` and Windows `\` path separators as well as Windows drive-relative
    // prefixes (`C:foo.png`) consistently on all OSes.
    let after_sep = raw.rsplit(['/', '\\']).next().unwrap_or("");
    let has_drive_prefix = {
        let bytes = after_sep.as_bytes();
        bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':'
    };
    let candidate = if has_drive_prefix {
        &after_sep[2..]
    } else {
        after_sep
    };
    let is_single_normal = {
        let mut comps = Path::new(candidate).components();
        matches!(comps.next(), Some(std::path::Component::Normal(_))) && comps.next().is_none()
    };
    let final_name =
        if !candidate.is_empty() && candidate != "." && candidate != ".." && is_single_normal {
            candidate
        } else {
            fallback_name
        };
    let final_path = target_dir.join(final_name);

    let had_dir_component = raw.contains('/') || raw.contains('\\') || has_drive_prefix;
    let same_target = Path::new(raw) == final_path;
    let warning = if had_dir_component && !same_target {
        Some(format!(
            "output_path {raw:?} directory component was stripped for runtime-dir safety; saved inside runtime screenshots directory at {}",
            final_path.display()
        ))
    } else {
        None
    };
    (final_path, warning)
}

/// Hard cap on nested `when` branches inside a batch flow.
pub const FLOW_MAX_DEPTH: u8 = 8;

/// Declarative predicate shared by the `assert` and `when` batch steps.
#[derive(Debug, Clone, Default)]
pub struct FlowCondition {
    pub label: Option<String>,
    pub text: Option<String>,
    pub identifier: Option<String>,
    pub role: Option<String>,
    pub element_ref: Option<String>,
    pub gone_label: Option<String>,
    pub gone_text: Option<String>,
    pub count_gte: Option<usize>,
    pub exact: bool,
}

/// Outcome of evaluating a [`FlowCondition`] against one AX snapshot.
#[derive(Debug, Clone, Default)]
pub struct FlowConditionState {
    pub matched: bool,
    pub matched_count: usize,
    pub matched_refs: Vec<String>,
    pub checked: usize,
    pub tree_element_count: usize,
}

impl FlowConditionState {
    pub fn to_json(&self) -> Value {
        serde_json::json!({
            "matched": self.matched,
            "matched_count": self.matched_count,
            "matched_refs": self.matched_refs,
            "checked": self.checked,
            "tree_element_count": self.tree_element_count,
        })
    }
}

impl FlowCondition {
    /// Build a condition from a step/`condition` object.
    ///
    /// Accepts `label`, `text`, `identifier`, `role`, `ref`/`element_ref`,
    /// `gone_label`, `gone_text`, `count_gte`, and `exact`.
    pub fn from_value(val: &Value) -> CoreResult<Self> {
        let obj = val.as_object().ok_or_else(|| {
            CoreError::coded(
                "INVALID_PARAMS",
                "flow condition must be a JSON object with at least one predicate",
            )
        })?;
        let str_field = |keys: &[&str]| -> CoreResult<Option<String>> {
            let mut found: Option<String> = None;
            for k in keys {
                if let Some(v) = obj.get(*k)
                    && !v.is_null()
                {
                    let Some(s) = v.as_str() else {
                        return Err(CoreError::coded(
                            "INVALID_PARAMS",
                            format!("flow condition field `{k}` must be a string"),
                        ));
                    };
                    let trimmed = s.trim();
                    if !trimmed.is_empty() && found.is_none() {
                        found = Some(trimmed.to_string());
                    }
                }
            }
            Ok(found)
        };
        let count_gte = match obj.get("count_gte") {
            None | Some(Value::Null) => None,
            Some(v) => {
                let Some(n) = v.as_u64() else {
                    return Err(CoreError::coded(
                        "INVALID_PARAMS",
                        "flow condition field `count_gte` must be a non-negative integer",
                    ));
                };
                Some(n as usize)
            }
        };
        let exact = match obj.get("exact") {
            None | Some(Value::Null) => false,
            Some(v) => v.as_bool().ok_or_else(|| {
                CoreError::coded(
                    "INVALID_PARAMS",
                    "flow condition field `exact` must be a boolean",
                )
            })?,
        };
        let element_ref = str_field(&["ref", "element_ref"])?;
        if let Some(ref raw_ref) = element_ref
            && parse_flow_ref(raw_ref).is_none()
        {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                format!(
                    "flow condition field `ref` must be a positive 1-based element ref like `@e1`, got `{raw_ref}`"
                ),
            ));
        }
        let cond = Self {
            label: str_field(&["label"])?,
            text: str_field(&["text"])?,
            identifier: str_field(&["identifier"])?,
            role: str_field(&["role"])?,
            element_ref,
            gone_label: str_field(&["gone_label"])?,
            gone_text: str_field(&["gone_text"])?,
            count_gte,
            exact,
        };
        if cond.is_empty() {
            return Err(CoreError::with_hint(
                "INVALID_PARAMS",
                "flow condition needs one of label, text, identifier, role, ref, gone_label, gone_text, count_gte",
                "Example: {\"action\":\"assert\",\"label\":\"Wi-Fi\",\"timeout\":5}",
            ));
        }
        Ok(cond)
    }

    pub fn is_empty(&self) -> bool {
        self.label.is_none()
            && self.text.is_none()
            && self.identifier.is_none()
            && self.role.is_none()
            && self.element_ref.is_none()
            && self.gone_label.is_none()
            && self.gone_text.is_none()
            && self.count_gte.is_none()
    }

    pub fn needs_identifier(&self) -> bool {
        self.identifier.is_some()
    }

    /// Human-readable predicate, echoed back in `assert` / `when` results.
    pub fn describe(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        if let Some(v) = &self.label {
            parts.push(format!("label~{v}"));
        }
        if let Some(v) = &self.text {
            parts.push(format!("text~{v}"));
        }
        if let Some(v) = &self.identifier {
            parts.push(format!("identifier={v}"));
        }
        if let Some(v) = &self.role {
            parts.push(format!("role={v}"));
        }
        if let Some(v) = &self.element_ref {
            parts.push(format!("ref={v}"));
        }
        if let Some(v) = &self.gone_label {
            parts.push(format!("gone_label~{v}"));
        }
        if let Some(v) = &self.gone_text {
            parts.push(format!("gone_text~{v}"));
        }
        if let Some(v) = self.count_gte {
            parts.push(format!("count>={v}"));
        }
        if parts.is_empty() {
            "(empty)".to_string()
        } else {
            parts.join(" && ")
        }
    }

    /// Evaluate against a serialized AX element array (`@eN` refs are 1-based indexes).
    pub fn evaluate(&self, elements: &[Value]) -> FlowConditionState {
        let mut state = FlowConditionState {
            checked: elements.len(),
            tree_element_count: elements.len(),
            ..Default::default()
        };
        let mut positive_found = 0usize;
        let requires_positive = self.label.is_some()
            || self.text.is_some()
            || self.identifier.is_some()
            || self.role.is_some()
            || self.element_ref.is_some();
        for (index, el) in elements.iter().enumerate() {
            if self.role.as_deref().is_some_and(|want| {
                !el.get("role")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .eq_ignore_ascii_case(want)
            }) {
                continue;
            }
            if let Some(want) = self.identifier.as_deref() {
                if el.get("identifier").and_then(Value::as_str) != Some(want) {
                    continue;
                }
            }
            if let Some(want) = self.label.as_deref() {
                let label = el.get("label").and_then(Value::as_str).unwrap_or("");
                if !text_matches(label, want, self.exact) {
                    continue;
                }
            }
            if let Some(want) = self.text.as_deref() {
                let haystack = ["label", "value", "hint", "identifier"]
                    .iter()
                    .filter_map(|k| el.get(*k).and_then(Value::as_str))
                    .collect::<Vec<_>>()
                    .join("\u{1f}");
                if !text_matches(&haystack, want, self.exact) {
                    continue;
                }
            }
            if let Some(want) = self.element_ref.as_deref() {
                let want_idx = parse_flow_ref(want);
                if want_idx != Some(index + 1) {
                    continue;
                }
            }
            if requires_positive {
                positive_found += 1;
                state.matched_refs.push(format!("@e{}", index + 1));
            }
        }

        let gone_ok = !self.gone_label.as_deref().is_some_and(|want| {
            elements.iter().any(|el| {
                text_matches(
                    el.get("label").and_then(Value::as_str).unwrap_or(""),
                    want,
                    self.exact,
                )
            })
        }) && !self.gone_text.as_deref().is_some_and(|want| {
            elements.iter().any(|el| {
                ["label", "value", "hint", "identifier"]
                    .iter()
                    .filter_map(|k| el.get(*k).and_then(Value::as_str))
                    .any(|s| text_matches(s, want, self.exact))
            })
        });

        let count_ok = self.count_gte.is_none_or(|n| positive_found >= n);
        state.matched_count = positive_found;
        state.matched = gone_ok && count_ok && (!requires_positive || positive_found > 0);
        state
    }
}

/// Build `@eN` → tap target bindings for an AX element array.
///
/// `read_list` hands out refs that belong to the AX tree, which is not the same
/// numbering as an `observe --som` capture. Storing the bindings lets a later
/// `tap` / `press` step use `{"ref":"@e3"}` without a fresh observation.
fn ax_ref_map(elements: &[Value]) -> Value {
    let mut map = Map::new();
    for (index, el) in elements.iter().enumerate() {
        let center = el.get("frame").and_then(|f| {
            let x = f.get("x").and_then(Value::as_f64)?;
            let y = f.get("y").and_then(Value::as_f64)?;
            let w = f.get("w").and_then(Value::as_f64)?;
            let h = f.get("h").and_then(Value::as_f64)?;
            Some((x + w / 2.0, y + h / 2.0))
        });
        map.insert(
            format!("@e{}", index + 1),
            serde_json::json!({
                "ref": format!("@e{}", index + 1),
                "index": index,
                "role": el.get("role"),
                "label": el.get("label"),
                "identifier": el.get("identifier"),
                "x": center.map(|c| c.0),
                "y": center.map(|c| c.1),
            }),
        );
    }
    Value::Object(map)
}

/// Rewrite a `read_list`-style `@eN` ref into a concrete target (label, identifier,
/// or point coordinates) so the action never collides with observation refs.
fn resolve_flow_ax_ref(mut step: Value, vars: &Map<String, Value>) -> Value {
    let Some(obj) = step.as_object_mut() else {
        return step;
    };
    if obj.get("label").is_some()
        || obj.get("x").is_some()
        || obj.get("identifier").is_some()
        || obj.get("selector").is_some()
    {
        return step;
    }
    let Some(ref_val) = obj
        .get("ref")
        .or_else(|| obj.get("element_ref"))
        .and_then(Value::as_str)
        .map(ToString::to_string)
    else {
        return step;
    };
    let Some(entry) = lookup_flow_var(vars, &format!("__ax_refs.{ref_val}")) else {
        return step;
    };
    let label = entry
        .get("label")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let identifier = entry
        .get("identifier")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let mut resolved = false;
    // Prefer stable accessibility `identifier` over possibly-duplicated `label`.
    if let Some(identifier) = identifier {
        obj.insert("identifier".into(), Value::String(identifier.to_string()));
        resolved = true;
    } else if let Some(label) = label {
        obj.insert("label".into(), Value::String(label.to_string()));
        resolved = true;
    } else if let (Some(x), Some(y)) = (
        entry.get("x").and_then(Value::as_f64),
        entry.get("y").and_then(Value::as_f64),
    ) {
        obj.insert("x".into(), serde_json::json!(x));
        obj.insert("y".into(), serde_json::json!(y));
        obj.entry("coord_space".to_string())
            .or_insert_with(|| Value::String("point".into()));
        resolved = true;
    }
    if resolved {
        obj.remove("ref");
        obj.remove("element_ref");
    }
    step
}

/// Parse a boolean-ish environment variable flag (`1`, `true`, `yes`).
#[cfg(feature = "onnx")]
fn env_flag_truthy(var: &str) -> bool {
    std::env::var(var)
        .ok()
        .map(|v| {
            let trimmed = v.trim();
            trimmed == "1"
                || trimmed.eq_ignore_ascii_case("true")
                || trimmed.eq_ignore_ascii_case("yes")
        })
        .unwrap_or(false)
}

/// Decide whether `observe()` should auto-fetch ONNX OCR weights before calling
/// `extract_elements()`.
///
/// Only returns `true` when ONNX OCR will actually be used:
/// - Skips when `AGENT_IPHONE_OFFLINE=1` or `AGENT_IPHONE_NO_MODEL_AUTO_FETCH=1`.
/// - Skips for `None`, `Ax`, and `Ocr` (Tesseract-only) modes.
/// - On macOS where Apple Vision is available, skips unless `mode == ElementsMode::Vision`
///   so sparse-AX `observe(auto)` / `observe(hybrid)` never stalls on model downloads.
#[cfg(any(feature = "onnx", test))]
fn should_auto_fetch_onnx_ocr_models(
    mode: ElementsMode,
    apple_vision_available: bool,
    offline: bool,
    no_auto_fetch: bool,
) -> bool {
    if offline || no_auto_fetch {
        return false;
    }
    match mode {
        ElementsMode::None | ElementsMode::Ax | ElementsMode::Ocr => false,
        ElementsMode::Vision => true,
        ElementsMode::Auto | ElementsMode::Hybrid => !apple_vision_available,
    }
}

/// Strategy chosen for ONNX OCR weight fetching in `observe()`.
#[cfg(any(feature = "onnx", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OnnxOcrFetchAction {
    Skip,
    VerifyCachedSync,
    PrefetchBackground,
}

#[cfg(any(feature = "onnx", test))]
fn decide_onnx_ocr_fetch_action(
    mode: ElementsMode,
    apple_vision_available: bool,
    offline: bool,
    no_auto_fetch: bool,
    ocr_already_cached: bool,
) -> OnnxOcrFetchAction {
    if !should_auto_fetch_onnx_ocr_models(mode, apple_vision_available, offline, no_auto_fetch) {
        return OnnxOcrFetchAction::Skip;
    }
    if ocr_already_cached {
        OnnxOcrFetchAction::VerifyCachedSync
    } else {
        OnnxOcrFetchAction::PrefetchBackground
    }
}

fn parse_flow_optional_nonneg_f64(step: &Value, key: &str) -> CoreResult<Option<f64>> {
    match step.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => match v.as_f64() {
            Some(n) if n.is_finite() && n >= 0.0 => Ok(Some(n)),
            _ => Err(CoreError::coded(
                "INVALID_PARAMS",
                format!("flow step field `{key}` must be a finite non-negative number"),
            )),
        },
    }
}

fn parse_flow_optional_bool(step: &Value, key: &str) -> CoreResult<Option<bool>> {
    match step.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => match v.as_bool() {
            Some(b) => Ok(Some(b)),
            None => Err(CoreError::coded(
                "INVALID_PARAMS",
                format!("flow step field `{key}` must be a boolean"),
            )),
        },
    }
}

/// Strictly local, zero-network-I/O element extraction for `observe()` (`W1-4` / `W1-5`).
///
/// Consumes an already-decoded [`image::RgbImage`] directly for ONNX Vision/OCR
/// (`recognize_with_onnx_local_only_rgb` — zero redundant PNG encode/decode) and encodes
/// PNG lazily only if macOS `AppleVisionEngine` or `TesseractEngine` fallback needs bytes
/// and no `encoded_hint` is already available.
fn extract_elements_nonblocking_local_rgb(
    rgb: &image::RgbImage,
    encoded_hint: Option<&[u8]>,
    mode: ElementsMode,
    options: &OcrOptions,
) -> CoreResult<(Vec<UiElement>, &'static str, bool)> {
    let encode_once = || -> CoreResult<Vec<u8>> {
        let mut buf = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(rgb.clone())
            .write_to(&mut buf, image::ImageFormat::Png)
            .map_err(|e| CoreError::Vision(e.into()))?;
        Ok(buf.into_inner())
    };
    match mode {
        ElementsMode::None => Ok((Vec::new(), "none", false)),
        ElementsMode::Ax => Ok((Vec::new(), "ax", false)),
        ElementsMode::Ocr | ElementsMode::Hybrid | ElementsMode::Vision | ElementsMode::Auto => {
            let effective_opts = if mode == ElementsMode::Ocr && !options.skip_icon_detector {
                let mut o = options.clone();
                o.skip_icon_detector = true;
                std::borrow::Cow::Owned(o)
            } else {
                std::borrow::Cow::Borrowed(options)
            };
            let apple = AppleVisionEngine::new();
            let mut encoded_fallback: Option<Vec<u8>> = None;
            if apple.is_available() {
                let bytes = match encoded_hint {
                    Some(b) => b,
                    None => {
                        encoded_fallback = Some(encode_once()?);
                        encoded_fallback.as_deref().unwrap_or(&[])
                    }
                };
                match apple.extract(bytes, &effective_opts) {
                    Ok(els) => return Ok((els, apple.name(), false)),
                    Err(err) => {
                        tracing::warn!(
                            "Apple Vision OCR failed ({err}); falling back to local ONNX/Tesseract"
                        );
                    }
                }
            }
            #[allow(unused_mut)]
            let mut needs_bg_prefetch = false;
            #[cfg(feature = "onnx")]
            {
                match agent_iphone_vision::recognize_with_onnx_local_only_rgb(
                    rgb,
                    encoded_hint,
                    &effective_opts,
                    None,
                ) {
                    Ok(els) => {
                        let eng = if effective_opts.skip_icon_detector {
                            "onnx-ocr"
                        } else {
                            "onnx-vision"
                        };
                        return Ok((els, eng, false));
                    }
                    Err(agent_iphone_vision::VisionError::Unavailable(reason)) => {
                        tracing::debug!(
                            "Local ONNX OCR unavailable ({reason}); deferring to background prefetch and Tesseract fallback"
                        );
                        needs_bg_prefetch = true;
                    }
                    Err(err) => {
                        tracing::warn!(
                            "Local ONNX OCR inference failed ({err}); falling back to Tesseract"
                        );
                    }
                }
            }
            let bytes = match encoded_hint {
                Some(b) => b,
                None => {
                    if encoded_fallback.is_none() {
                        encoded_fallback = Some(encode_once()?);
                    }
                    encoded_fallback.as_deref().unwrap_or(&[])
                }
            };
            let (els, eng) = extract_elements(bytes, ElementsMode::Ocr, options)?;
            Ok((els, eng, needs_bg_prefetch))
        }
    }
}

#[cfg(feature = "onnx")]
static ONNX_OCR_PREFETCH_IN_FLIGHT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[cfg(feature = "onnx")]
fn spawn_onnx_ocr_prefetch_background() {
    if ONNX_OCR_PREFETCH_IN_FLIGHT
        .compare_exchange(
            false,
            true,
            std::sync::atomic::Ordering::AcqRel,
            std::sync::atomic::Ordering::Acquire,
        )
        .is_ok()
    {
        // Use a detached OS thread rather than `tokio::task::spawn_blocking` so one-shot
        // CLI invocations never block Tokio runtime shutdown waiting for a model download.
        let spawned = std::thread::Builder::new()
            .name("onnx-ocr-prefetch".to_string())
            .spawn(|| {
                let res = std::panic::catch_unwind(|| agent_iphone_vision::ensure_ocr_models(None));
                ONNX_OCR_PREFETCH_IN_FLIGHT.store(false, std::sync::atomic::Ordering::Release);
                match res {
                    Ok(Ok(_)) => {
                        tracing::info!("Background Korean OCR model prefetch completed");
                    }
                    Ok(Err(err)) => {
                        tracing::warn!(
                            "Background Korean OCR model prefetch failed ({err}); OCR falls back"
                        );
                    }
                    Err(_) => {
                        tracing::warn!("Background Korean OCR model prefetch panicked");
                    }
                }
            });
        if let Err(err) = spawned {
            ONNX_OCR_PREFETCH_IN_FLIGHT.store(false, std::sync::atomic::Ordering::Release);
            tracing::warn!("Failed to spawn background Korean OCR prefetch thread: {err}");
        }
    }
}

/// Trigger single-flight non-blocking ONNX OCR weight prefetch/repair on cold or corrupt
/// cache using strictly local verification (`are_onnx_ocr_models_verified_local`) — NEVER
/// performs blocking network I/O on the `observe()` path.
#[cfg(feature = "onnx")]
fn maybe_prefetch_onnx_ocr_models_nonblocking(mode: ElementsMode) {
    let apple_available = AppleVisionEngine::new().is_available();
    let offline = env_flag_truthy("AGENT_IPHONE_OFFLINE");
    let no_auto_fetch = env_flag_truthy("AGENT_IPHONE_NO_MODEL_AUTO_FETCH");
    let already_verified = agent_iphone_vision::are_onnx_ocr_models_verified_local(None);
    match decide_onnx_ocr_fetch_action(
        mode,
        apple_available,
        offline,
        no_auto_fetch,
        already_verified,
    ) {
        OnnxOcrFetchAction::Skip => {}
        OnnxOcrFetchAction::VerifyCachedSync => {
            if let Err(err) = agent_iphone_vision::ensure_ocr_models_local_only(None) {
                tracing::warn!(
                    "Local cached Korean OCR verification failed ({err}); scheduling background repair"
                );
                spawn_onnx_ocr_prefetch_background();
            }
        }
        OnnxOcrFetchAction::PrefetchBackground => {
            spawn_onnx_ocr_prefetch_background();
        }
    }
}

/// Parse `@e12` / `e12` / `12` into a 1-based element index.
fn parse_flow_ref(raw: &str) -> Option<usize> {
    let trimmed = raw.trim();
    let trimmed = trimmed.strip_prefix('@').unwrap_or(trimmed);
    let digits = trimmed
        .strip_prefix('e')
        .or_else(|| trimmed.strip_prefix('E'))
        .unwrap_or(trimmed);
    digits.parse::<usize>().ok().filter(|v| *v > 0)
}

/// Case-insensitive substring (or exact, when `exact`) match used by flow predicates.
fn text_matches(haystack: &str, needle: &str, exact: bool) -> bool {
    if needle.is_empty() {
        return true;
    }
    if exact {
        haystack.trim().eq_ignore_ascii_case(needle.trim())
    } else {
        haystack.to_lowercase().contains(&needle.to_lowercase())
    }
}

/// Resolve `{{name}}` / `{{name.path.0.label}}` against variables captured by earlier
/// flow steps (`read_list` with `store`). Values that are themselves non-strings are
/// serialized as JSON. Unresolved placeholders are left untouched so `interpolate_templates`
/// and the caller still see them.
fn interpolate_flow_vars(val: &Value, vars: &Map<String, Value>) -> Value {
    match val {
        Value::String(s) => {
            if !s.contains("{{") || vars.is_empty() {
                return val.clone();
            }
            let mut out = String::new();
            let mut rest = s.as_str();
            while let Some(start) = rest.find("{{") {
                out.push_str(&rest[..start]);
                let after = &rest[start + 2..];
                let Some(end_rel) = after.find("}}") else {
                    out.push_str(&rest[start..]);
                    return Value::String(out);
                };
                let token = after[..end_rel].trim();
                match lookup_flow_var(vars, token) {
                    Some(v) => match v {
                        Value::String(vs) => out.push_str(vs),
                        other => out.push_str(&other.to_string()),
                    },
                    None => {
                        out.push_str(&rest[start..start + 2 + end_rel + 2]);
                    }
                }
                rest = &after[end_rel + 2..];
            }
            out.push_str(rest);
            Value::String(out)
        }
        Value::Array(arr) => {
            Value::Array(arr.iter().map(|i| interpolate_flow_vars(i, vars)).collect())
        }
        Value::Object(map) => {
            let mut out = Map::new();
            for (k, v) in map {
                out.insert(k.clone(), interpolate_flow_vars(v, vars));
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

fn lookup_flow_var<'a>(vars: &'a Map<String, Value>, path: &str) -> Option<&'a Value> {
    if path.is_empty() {
        return None;
    }
    let mut segments = path.split('.');
    let head = segments.next()?;
    let mut cur = vars.get(head)?;
    for seg in segments {
        cur = match cur {
            Value::Object(map) => map.get(seg)?,
            Value::Array(arr) => arr.get(seg.parse::<usize>().ok()?)?,
            _ => return None,
        };
    }
    Some(cur)
}

fn interpolate_templates(val: &Value, args: &Map<String, Value>) -> Value {
    match val {
        Value::String(s) => {
            let mut out = s.clone();
            for (k, v) in args {
                let needle = format!("{{{{{k}}}}}");
                let rep = match v {
                    Value::String(vs) => vs.clone(),
                    other => other.to_string(),
                };
                out = out.replace(&needle, &rep);
            }
            Value::String(out)
        }
        Value::Array(arr) => {
            Value::Array(arr.iter().map(|i| interpolate_templates(i, args)).collect())
        }
        Value::Object(map) => {
            let mut out = Map::new();
            for (k, v) in map {
                out.insert(k.clone(), interpolate_templates(v, args));
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

impl PhoneClient {
    /// Dispatch a JSON-RPC daemon method directly on this `PhoneClient`.
    pub async fn dispatch_ipc_method(&self, method: &str, params: Value) -> CoreResult<Value> {
        self.dispatch_ipc_method_with_peer(method, params, None)
            .await
    }

    async fn dispatch_ipc_method_with_peer(
        &self,
        method: &str,
        mut params: Value,
        peer: Option<PeerCredentials>,
    ) -> CoreResult<Value> {
        let mcp_meta = take_mcp_meta(&mut params);
        let param_require_passkey = params
            .as_object_mut()
            .and_then(|o| o.remove("require_passkey"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let process_bound = params
            .as_object_mut()
            .and_then(|o| o.remove("_process_bound"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let claimed_owner_pid = params
            .as_object_mut()
            .and_then(|o| o.remove("_owner_pid"))
            .and_then(|v| v.as_u64())
            .and_then(|v| u32::try_from(v).ok());
        let claimed_start_ticks = params
            .as_object_mut()
            .and_then(|o| o.remove("_owner_start_ticks"))
            .and_then(|v| v.as_u64());
        let requested_lock_policy = params
            .as_object_mut()
            .and_then(|o| o.remove("_lock_policy"))
            .and_then(|v| v.as_str().and_then(LockPolicy::parse));
        // Fail closed over real IPC (`peer.is_some()`): require callers to assert control capability
        // via `_allow_auto_acquire: true` so read-only CLI/IPC clients never auto-acquire a lock.
        let client_allow_auto_acquire = params
            .as_object_mut()
            .and_then(|o| o.remove("_allow_auto_acquire"))
            .and_then(|v| v.as_bool())
            .unwrap_or_else(|| peer.is_none() && self.policy.allow_control);
        // Over real IPC (`peer.is_some()`), derive process identity strictly from kernel-verified
        // `peer.pid` + daemon-side `/proc/<pid>/stat` start ticks; never trust caller-supplied PIDs.
        let owner_process = if peer.is_some() {
            peer.and_then(|p| p.pid).map(|peer_pid| ProcessIdentity {
                pid: peer_pid,
                start_ticks: process_start_ticks(peer_pid),
            })
        } else if process_bound {
            claimed_owner_pid.map(|pid| ProcessIdentity {
                pid,
                start_ticks: claimed_start_ticks.or_else(|| process_start_ticks(pid)),
            })
        } else {
            None
        };
        let force_passkey = param_require_passkey
            || self.approval_broker.always_require_passkey()
            || crate::approval::task_force_require_passkey();

        // Enforce E-STOP and adaptive/strict/advisory control-lock admission BEFORE opening a
        // trajectory step so competing denied callers never pollute an active session and
        // auto-acquired sessions capture Step #1 natively (including screenshots & AX trees).
        let session_key = params
            .get("session_key")
            .and_then(Value::as_str)
            .map(ToString::to_string);
        let owner_hint = params
            .get("owner")
            .and_then(Value::as_str)
            .map(ToString::to_string);
        let admit = self
            .ensure_admitted_for_call(
                method,
                &params,
                requested_lock_policy,
                client_allow_auto_acquire,
                session_key.as_deref(),
                owner_hint.as_deref(),
                owner_process,
                "ipc",
            )
            .await?;

        let started_at = Instant::now();
        let should_record = self.trajectory.is_enabled()
            && !matches!(
                method,
                "ping"
                    | "daemon_status"
                    | "trajectory_status"
                    | "phone_trajectory_status"
                    | "fleet_devices"
                    | "phone_fleet_devices"
            );
        let is_lock_method = matches!(
            method,
            "control_lock"
                | "phone_control_lock"
                | "wait_ready"
                | "wait-ready"
                | "watch_ready"
                | "watch-ready"
                | "phone_wait_ready"
        );
        let req_snapshot = if should_record {
            Some(params.clone())
        } else {
            None
        };
        let step_token = if should_record {
            let lease_snap = self.control_lock.active_lease_snapshot().ok().flatten();
            let halted = self.trajectory_halted_reason();
            self.trajectory
                .check_lease_expiry(lease_snap.as_ref(), halted);
            if halted.is_none() {
                self.trajectory.begin_step("ipc", None, lease_snap.as_ref())
            } else {
                None
            }
        } else {
            None
        };

        let ctx = TrajectoryCallContext {
            in_outer_step: true,
            source: "ipc",
            parent_seq: self.trajectory.current_next_seq(),
            step_id: step_token.as_ref().map(|t| t.step_id()),
            suppress_unchanged_screenshots: false,
        };
        let call_meta = Arc::new(TrajectoryCallMeta::new(
            method.to_string(),
            "ipc",
            peer.and_then(|p| p.pid),
            peer.and_then(|p| p.uid),
            mcp_meta.clone(),
            req_snapshot.clone().unwrap_or(Value::Null),
            started_at,
        ));

        let fut = async {
            if force_passkey {
                crate::approval::FORCE_REQUIRE_PASSKEY
                    .scope(
                        true,
                        Box::pin(self.dispatch_ipc_method_inner(method, params, owner_process)),
                    )
                    .await
            } else {
                Box::pin(self.dispatch_ipc_method_inner(method, params, owner_process)).await
            }
        };
        let result = TRAJECTORY_CALL_META
            .scope(
                Arc::clone(&call_meta),
                TRAJECTORY_CALL_CONTEXT.scope(ctx, fut),
            )
            .await;

        let rolled_back = match &result {
            Err(err) => {
                self.maybe_rollback_auto_acquire(&admit, session_key.as_deref(), err)
                    .await
            }
            Ok(_) => false,
        };

        if should_record && !rolled_back {
            let step_input = match &result {
                Ok(val) => StepRecordInput {
                    method: method.to_string(),
                    peer_pid: peer.and_then(|p| p.pid),
                    peer_uid: peer.and_then(|p| p.uid),
                    mcp_meta,
                    request: req_snapshot.unwrap_or(Value::Null),
                    ok: true,
                    error_code: None,
                    error_message: None,
                    response: Some(val.clone()),
                },
                Err(err) => StepRecordInput {
                    method: method.to_string(),
                    peer_pid: peer.and_then(|p| p.pid),
                    peer_uid: peer.and_then(|p| p.uid),
                    mcp_meta,
                    request: req_snapshot.unwrap_or(Value::Null),
                    ok: false,
                    error_code: Some(err.code().to_string()),
                    error_message: Some(err.to_string()),
                    response: None,
                },
            };
            let opened_sid = if result.is_ok() && is_lock_method {
                call_meta.opened_session_id()
            } else {
                None
            };
            if let Some(tok) = step_token {
                let recorded = self.trajectory.finish_step(Some(tok), step_input.clone());
                if recorded.is_none()
                    && let Some(ref sid) = opened_sid
                {
                    self.trajectory
                        .record_post_acquire_step("ipc", started_at, sid, step_input);
                }
            } else if let Some(ref sid) = opened_sid {
                self.trajectory
                    .record_post_acquire_step("ipc", started_at, sid, step_input);
            }
        }
        result
    }

    async fn dispatch_ipc_method_inner(
        &self,
        method: &str,
        params: Value,
        owner_process: Option<ProcessIdentity>,
    ) -> CoreResult<Value> {
        if !matches!(
            method,
            "ping"
                | "daemon_status"
                | "daemon_sleep"
                | "trajectory_status"
                | "phone_trajectory_status"
        ) {
            self.touch_activity().await;
        }
        match method {
            "ping" | "daemon_status" => Ok(self.daemon_health().await),
            "trajectory_status" | "phone_trajectory_status" => Ok(serde_json::json!({
                "ok": true,
                "trajectory_capture": self.trajectory.status(),
            })),
            "daemon_sleep" => {
                let end_ka = params
                    .get("end_keep_awake")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                self.daemon_sleep(end_ka).await
            }
            "devices" | "phone_devices" => {
                let include_mdns = params
                    .get("include_mdns")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                self.devices_with_options(include_mdns).await
            }
            "capabilities" | "phone_capabilities" => Ok(self.capabilities().await),
            "status" | "phone_status" => Box::pin(self.status()).await,
            "control_lock" | "phone_control_lock" => {
                let raw_op = params
                    .get("operation")
                    .or_else(|| params.get("action"))
                    .and_then(Value::as_str)
                    .unwrap_or("status")
                    .trim()
                    .to_ascii_lowercase();
                if matches!(raw_op.as_str(), "wait" | "watch") {
                    let opts: WaitLockOptions = serde_json::from_value(strip_null_fields(params))?;
                    Ok(serde_json::to_value(
                        Box::pin(self.wait_control_lock_with_process(&opts, owner_process)).await?,
                    )?)
                } else {
                    let resp = Box::pin(
                        self.control_lock_with_process(
                            &raw_op,
                            params.get("session_key").and_then(Value::as_str),
                            params.get("owner").and_then(Value::as_str),
                            params.get("reason").and_then(Value::as_str),
                            params.get("ttl").and_then(Value::as_u64),
                            params
                                .get("end_keep_awake")
                                .and_then(Value::as_bool)
                                .unwrap_or(false),
                            owner_process,
                        ),
                    )
                    .await?;
                    Ok(serde_json::to_value(resp)?)
                }
            }
            "wait_ready" | "wait-ready" | "watch_ready" | "watch-ready" | "phone_wait_ready" => {
                let opts: WaitReadyOptions = serde_json::from_value(strip_null_fields(params))?;
                Box::pin(self.wait_ready_with_process(&opts, owner_process)).await
            }
            "apps" | "phone_apps" => {
                let q = params.get("query").and_then(Value::as_str);
                let hidden = params
                    .get("include_hidden")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let internal = params
                    .get("include_internal")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let apps = self.apps(q, hidden, internal).await?;
                Ok(serde_json::json!({ "ok": true, "count": apps.len(), "apps": apps }))
            }
            "icons" | "phone_icons" => {
                let icons = self.icons().await?;
                Ok(serde_json::json!({ "ok": true, "count": icons.len(), "icons": icons }))
            }
            "observe" | "phone_observe" => {
                let opts: ObserveOptions = serde_json::from_value(strip_null_fields(params))?;
                Ok(serde_json::to_value(Box::pin(self.observe(&opts)).await?)?)
            }
            "act" | "phone_act" => {
                let act: PhoneAction = serde_json::from_value(strip_null_fields(params))?;
                Box::pin(self.act(&act)).await
            }
            "read" | "phone_read" => {
                self.read_with_fallback(
                    params
                        .get("app_only")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                    params
                        .get("include_offscreen")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                    params.get("full").and_then(Value::as_bool).unwrap_or(false),
                    params.get("raw").and_then(Value::as_bool).unwrap_or(false),
                    params.get("max_age_ms").and_then(Value::as_u64),
                    params.get("fallback").and_then(Value::as_str),
                )
                .await
            }
            "find" | "phone_find" => {
                let sel = params
                    .get("selector")
                    .ok_or_else(|| CoreError::coded("INVALID_PARAMS", "selector is required"))?;
                self.find(
                    sel,
                    params
                        .get("include_offscreen")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                    params
                        .get("limit")
                        .and_then(Value::as_u64)
                        .map(|v| v as usize),
                )
                .await
            }
            "pause" | "phone_pause" => {
                self.release_hid_for_human(
                    params
                        .get("reason")
                        .and_then(Value::as_str)
                        .map(ToString::to_string),
                )
                .await
            }
            "resume" => {
                if let Some(token) = params
                    .get("resume_token")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    let explicit_device_id = params
                        .get("device_id")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty());
                    let resolved_udid = match explicit_device_id {
                        Some(id) => id.to_string(),
                        None => self.resolve_device_udid().await,
                    };
                    self.resume_with_token(token, &resolved_udid).await
                } else {
                    Err(CoreError::with_details(
                        "RESUME_TOKEN_REQUIRED",
                        "Token-free remote/agent RPC resume is disabled. Provide a valid one-time 'resume_token' or run the local human operator CLI.",
                        Some("Use `agent-iphone resume` from a local human operator terminal or pass a human-issued `resume_token`.".into()),
                        serde_json::json!({ "method": "resume" }),
                    ))
                }
            }
            "crashes" | "phone_crashes" => {
                let limit = params
                    .get("limit")
                    .and_then(Value::as_u64)
                    .map(|v| v as usize)
                    .unwrap_or(20);
                let process = params.get("process").and_then(Value::as_str);
                let include_retired = params
                    .get("include_retired")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                self.crashes_filtered(limit, process, include_retired).await
            }
            "estop" | "phone_estop" => {
                let action = params
                    .get("action")
                    .and_then(Value::as_str)
                    .unwrap_or("status")
                    .trim()
                    .to_ascii_lowercase();
                let state = match action.as_str() {
                    "trigger" | "set" => {
                        return Err(CoreError::coded(
                            "OPERATOR_ONLY",
                            "Triggering a manual stop is restricted to the local operator CLI (`agent-iphone stop`) and cannot be invoked over RPC.",
                        ));
                    }
                    "clear" | "reset" => {
                        return Err(CoreError::coded(
                            "ESTOP_CLEAR_LOCAL_CLI_ONLY",
                            "Clearing an emergency stop is restricted to the local operator CLI (`agent-iphone estop --clear`) and cannot be invoked over RPC",
                        ));
                    }
                    _ => self.estop_status()?,
                };
                Ok(serde_json::to_value(state)?)
            }
            "doctor" | "phone_doctor" => {
                Box::pin(
                    self.doctor(
                        params
                            .get("reset_stream")
                            .and_then(Value::as_bool)
                            .unwrap_or(false),
                        params
                            .get("device_checks")
                            .and_then(Value::as_bool)
                            .unwrap_or(false),
                    ),
                )
                .await
            }
            "record" | "phone_record" => {
                let action = params
                    .get("action")
                    .and_then(Value::as_str)
                    .unwrap_or("status");
                let out_path = params.get("output_path").and_then(Value::as_str);
                let display_id = params
                    .get("display_id")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32);
                let rotation = params
                    .get("rotation")
                    .and_then(Value::as_u64)
                    .map(|v| v as u16);
                let max_seconds = params.get("max_seconds").and_then(Value::as_f64);
                self.record(action, out_path, display_id, rotation, max_seconds)
                    .await
            }
            "syslog" | "phone_syslog" => {
                let action = params
                    .get("action")
                    .and_then(Value::as_str)
                    .unwrap_or("status");
                let pid = params.get("pid").and_then(Value::as_u64).map(|v| v as u32);
                let processes = params
                    .get("processes")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .map(ToString::to_string)
                            .collect()
                    })
                    .unwrap_or_default();
                let apps = params
                    .get("apps")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .map(ToString::to_string)
                            .collect()
                    })
                    .unwrap_or_default();
                let filter = SyslogFilter {
                    after: params.get("after").and_then(Value::as_u64),
                    grep: params
                        .get("grep")
                        .and_then(Value::as_str)
                        .map(ToString::to_string),
                    level: params
                        .get("level")
                        .and_then(Value::as_str)
                        .map(ToString::to_string),
                    max: params
                        .get("max")
                        .and_then(Value::as_u64)
                        .map(|v| v as usize),
                    pid,
                    processes,
                    apps,
                };
                self.syslog(action, &filter).await
            }
            "ax" | "phone_ax" => {
                let max_elements = params
                    .get("max_elements")
                    .and_then(Value::as_u64)
                    .map(|v| v as usize);
                self.ax_walk(max_elements).await
            }
            "push" | "push_file" | "phone_push" => {
                let local_path = params
                    .get("local_path")
                    .and_then(Value::as_str)
                    .ok_or_else(|| CoreError::coded("INVALID_PARAMS", "local_path is required"))?;
                let remote_path = params
                    .get("remote_path")
                    .and_then(Value::as_str)
                    .ok_or_else(|| CoreError::coded("INVALID_PARAMS", "remote_path is required"))?;
                let domain = params
                    .get("domain")
                    .and_then(Value::as_str)
                    .and_then(FileDomain::parse)
                    .unwrap_or(FileDomain::Temporary);
                let transport = if params.get("transport").and_then(Value::as_str) == Some("afc") {
                    FileTransport::Afc
                } else {
                    FileTransport::Coredevice
                };
                let identifier = params.get("identifier").and_then(Value::as_str);
                let session_key = params.get("session_key").and_then(Value::as_str);
                self.push_file(
                    Path::new(local_path),
                    remote_path,
                    domain,
                    identifier,
                    transport,
                    session_key,
                )
                .await
            }
            "pull" | "pull_file" | "phone_pull" => {
                let remote_path = params
                    .get("remote_path")
                    .and_then(Value::as_str)
                    .ok_or_else(|| CoreError::coded("INVALID_PARAMS", "remote_path is required"))?;
                let local_path = params
                    .get("local_path")
                    .and_then(Value::as_str)
                    .ok_or_else(|| CoreError::coded("INVALID_PARAMS", "local_path is required"))?;
                let overwrite = params
                    .get("overwrite")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let domain = params
                    .get("domain")
                    .and_then(Value::as_str)
                    .and_then(FileDomain::parse)
                    .unwrap_or(FileDomain::Temporary);
                let transport = if params.get("transport").and_then(Value::as_str) == Some("afc") {
                    FileTransport::Afc
                } else {
                    FileTransport::Coredevice
                };
                let identifier = params.get("identifier").and_then(Value::as_str);
                self.pull_file(
                    remote_path,
                    Path::new(local_path),
                    overwrite,
                    domain,
                    identifier,
                    transport,
                )
                .await
            }
            "wait" | "phone_wait" => {
                let opts: WaitOptions = serde_json::from_value(strip_null_fields(params))?;
                Box::pin(self.wait(&opts)).await
            }
            "wait_auth" | "phone_wait_auth" => {
                let opts: WaitAuthOptions = serde_json::from_value(strip_null_fields(params))?;
                Box::pin(self.wait_auth(&opts)).await
            }
            "batch" | "phone_batch" => {
                let steps: Vec<Value> = params
                    .get("steps")
                    .and_then(Value::as_array)
                    .cloned()
                    .ok_or_else(|| CoreError::coded("INVALID_PARAMS", "steps array is required"))?;
                let args_map = params.get("args").and_then(Value::as_object);
                let stop_on_error = params
                    .get("stop_on_error")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                let observe_after = params
                    .get("observe_after")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let observe_elements = params
                    .get("observe_elements")
                    .and_then(Value::as_str)
                    .map(ToString::to_string);
                let som = params.get("som").and_then(Value::as_bool).unwrap_or(false);
                let point_coords = params
                    .get("point_coords")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let include_image = params
                    .get("include_image")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let session_key = params
                    .get("session_key")
                    .and_then(Value::as_str)
                    .map(ToString::to_string);
                let list_elements_at_end = params
                    .get("list_elements_at_end")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let require_human_approval = params
                    .get("require_human_approval")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                Box::pin(self.batch_with_options(
                    &steps,
                    args_map,
                    &BatchOptions {
                        stop_on_error,
                        observe_after,
                        observe_elements,
                        som,
                        point_coords,
                        include_image,
                        list_elements_at_end,
                        require_human_approval,
                        session_key,
                    },
                ))
                .await
            }
            "script" | "phone_script" => {
                if params
                    .get("list_only")
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
                {
                    let scripts = crate::scripting::list_scripts();
                    return Ok(serde_json::json!({ "ok": true, "scripts": scripts }));
                }
                if let Some(show_name) = params.get("show").and_then(Value::as_str) {
                    let found = crate::scripting::find_script(show_name).ok_or_else(|| {
                        CoreError::coded(
                            "NOT_FOUND",
                            format!("saved script {show_name:?} not found"),
                        )
                    })?;
                    return Ok(serde_json::json!({ "ok": true, "script": found }));
                }
                let code = if let Some(c) = params
                    .get("code")
                    .and_then(Value::as_str)
                    .or_else(|| params.get("script").and_then(Value::as_str))
                {
                    c.to_string()
                } else if let Some(n) = params.get("name").and_then(Value::as_str) {
                    crate::scripting::find_script(n)
                        .ok_or_else(|| {
                            CoreError::coded("NOT_FOUND", format!("saved script {n:?} not found"))
                        })?
                        .source
                } else {
                    return Err(CoreError::coded(
                        "INVALID_PARAMS",
                        "Provide `code`, `name`, `list_only=true`, or `show`.",
                    ));
                };
                let script_args = params
                    .get("args")
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap_or_default();
                let req_allow_control = params
                    .get("allow_control")
                    .and_then(Value::as_bool)
                    .unwrap_or(self.policy.allow_control);
                let script_client = Arc::new(self.with_allow_control_clamped(req_allow_control));
                let res = crate::scripting::run_script(
                    script_client,
                    code,
                    crate::scripting::ScriptRunOptions {
                        args: script_args,
                        timeout_s: params.get("timeout_s").and_then(Value::as_f64),
                        memory_mb: params
                            .get("memory_mb")
                            .and_then(Value::as_u64)
                            .map(|v| v as usize),
                        session_key: params
                            .get("session_key")
                            .and_then(Value::as_str)
                            .map(ToString::to_string),
                    },
                )
                .await?;
                Ok(serde_json::to_value(res)?)
            }
            "dnd" | "phone_dnd" => {
                let action = params
                    .get("action")
                    .and_then(Value::as_str)
                    .unwrap_or("status");
                let focus = params.get("focus").and_then(Value::as_str);
                let control = params.get("control").and_then(Value::as_str);
                let session_key = params.get("session_key").and_then(Value::as_str);
                self.dnd(action, focus, control, session_key).await
            }
            "diagnose" | "phone_diagnose" => {
                let out = params.get("output_path").and_then(Value::as_str);
                Box::pin(self.diagnose(out)).await
            }
            "connect" | "phone_connect" => {
                let action = params
                    .get("action")
                    .and_then(Value::as_str)
                    .unwrap_or("list");
                let ip = params.get("ip").and_then(Value::as_str);
                let port = params.get("port").and_then(Value::as_u64).map(|v| v as u16);
                let udid = params.get("udid").and_then(Value::as_str);
                let tailnet_ip = params.get("tailnet_ip").and_then(Value::as_str);
                Box::pin(self.connect_with_tailnet(action, ip, port, udid, tailnet_ip)).await
            }
            "webview" | "phone_webview" => {
                let action = params
                    .get("action")
                    .and_then(Value::as_str)
                    .unwrap_or("list");
                let app_id = params
                    .get("app_id")
                    .or_else(|| params.get("bundle_id"))
                    .and_then(Value::as_str);
                let page_id = params.get("page_id").and_then(Value::as_u64);
                let expr = params
                    .get("expression")
                    .or_else(|| params.get("arg"))
                    .or_else(|| params.get("selector"))
                    .or_else(|| params.get("text"))
                    .and_then(Value::as_str);
                let await_promise = params
                    .get("await_promise")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                let session_key = params.get("session_key").and_then(Value::as_str);
                let require_human_approval = params
                    .get("require_human_approval")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let action_low = action.trim().to_ascii_lowercase();
                if matches!(action_low.as_str(), "dom" | "console" | "network") {
                    let collect_ms = params
                        .get("collect_ms")
                        .and_then(Value::as_u64)
                        .unwrap_or(1500);
                    Box::pin(self.webview_inspect_rich(&action_low, app_id, expr, collect_ms)).await
                } else if require_human_approval
                    && matches!(action_low.as_str(), "eval" | "evaluate")
                {
                    let target_ident = match (app_id.filter(|s| !s.trim().is_empty()), page_id) {
                        (Some(a), Some(p)) => Some(format!("{a}:{p}")),
                        (Some(a), None) => Some(a.to_string()),
                        (None, Some(p)) => Some(format!(":{p}")),
                        (None, None) => None,
                    };
                    Box::pin(self.act(&PhoneAction {
                        action: Some("webview_eval".into()),
                        identifier: target_ident,
                        text: expr.map(ToString::to_string),
                        exact: !await_promise,
                        session_key: session_key.map(ToString::to_string),
                        require_human_approval: true,
                        ..Default::default()
                    }))
                    .await
                } else {
                    Box::pin(self.webview(
                        action,
                        app_id,
                        page_id,
                        expr,
                        await_promise,
                        session_key,
                    ))
                    .await
                }
            }
            "open_url" | "phone_open_url" => {
                let url = params
                    .get("url")
                    .or_else(|| params.get("uri"))
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        CoreError::coded("INVALID_PARAMS", "url (or uri) is required")
                    })?;
                let bundle_id = params.get("bundle_id").and_then(Value::as_str);
                let confirm_risky = params
                    .get("confirm_risky")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let approval_card_id = params
                    .get("approval_card_id")
                    .and_then(Value::as_str)
                    .map(ToString::to_string);
                let session_key = params
                    .get("session_key")
                    .and_then(Value::as_str)
                    .map(ToString::to_string);
                Box::pin(self.open_url(
                    url,
                    bundle_id,
                    confirm_risky,
                    approval_card_id,
                    session_key,
                ))
                .await
            }
            "install_app" | "phone_install_app" => {
                let local_path = params
                    .get("local_path")
                    .or_else(|| params.get("path"))
                    .and_then(Value::as_str)
                    .ok_or_else(|| CoreError::coded("INVALID_PARAMS", "local_path is required"))?;
                let upgrade = params
                    .get("upgrade")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                let confirm_risky = params
                    .get("confirm_risky")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let approval_card_id = params
                    .get("approval_card_id")
                    .and_then(Value::as_str)
                    .map(ToString::to_string);
                let session_key = params
                    .get("session_key")
                    .and_then(Value::as_str)
                    .map(ToString::to_string);
                Box::pin(self.install_app(
                    Path::new(local_path),
                    upgrade,
                    confirm_risky,
                    approval_card_id,
                    session_key,
                ))
                .await
            }
            "uninstall_app" | "phone_uninstall_app" => {
                let bundle_id = params
                    .get("bundle_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| CoreError::coded("INVALID_PARAMS", "bundle_id is required"))?;
                let confirm_risky = params
                    .get("confirm_risky")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let approval_card_id = params
                    .get("approval_card_id")
                    .and_then(Value::as_str)
                    .map(ToString::to_string);
                let session_key = params
                    .get("session_key")
                    .and_then(Value::as_str)
                    .map(ToString::to_string);
                Box::pin(self.uninstall_app(
                    bundle_id,
                    confirm_risky,
                    approval_card_id,
                    session_key,
                ))
                .await
            }
            "location" | "phone_location" => {
                let action = params
                    .get("action")
                    .and_then(Value::as_str)
                    .map(|s| s.trim().to_ascii_lowercase())
                    .unwrap_or_else(|| {
                        if params.get("latitude").is_some() || params.get("lat").is_some() {
                            "set".to_string()
                        } else {
                            "scenarios".to_string()
                        }
                    });
                let session_key = params
                    .get("session_key")
                    .and_then(Value::as_str)
                    .map(ToString::to_string);
                match action.as_str() {
                    "set" => {
                        let lat = params
                            .get("latitude")
                            .or_else(|| params.get("lat"))
                            .and_then(Value::as_f64)
                            .ok_or_else(|| {
                                CoreError::coded("INVALID_PARAMS", "latitude is required")
                            })?;
                        let lon = params
                            .get("longitude")
                            .or_else(|| params.get("lon"))
                            .and_then(Value::as_f64)
                            .ok_or_else(|| {
                                CoreError::coded("INVALID_PARAMS", "longitude is required")
                            })?;
                        Box::pin(self.set_location(lat, lon, session_key)).await
                    }
                    "clear" | "reset" => Box::pin(self.clear_location(session_key)).await,
                    "scenarios" | "list" => self.list_location_scenarios().await,
                    other => Err(CoreError::coded(
                        "INVALID_PARAMS",
                        format!(
                            "unsupported location action {other:?}; expected set, clear, or scenarios"
                        ),
                    )),
                }
            }
            "appearance" | "phone_appearance" => {
                let style = params
                    .get("style")
                    .or_else(|| params.get("appearance"))
                    .and_then(Value::as_str);
                let action = params
                    .get("action")
                    .and_then(Value::as_str)
                    .map(|s| s.trim().to_ascii_lowercase())
                    .unwrap_or_else(|| {
                        if style.is_some() {
                            "set".to_string()
                        } else {
                            "get".to_string()
                        }
                    });
                match action.as_str() {
                    "get" | "status" => self.get_appearance().await,
                    "set" => {
                        let s = style.ok_or_else(|| {
                            CoreError::coded(
                                "INVALID_PARAMS",
                                "style (or appearance) is required ('light' or 'dark')",
                            )
                        })?;
                        let session_key = params
                            .get("session_key")
                            .and_then(Value::as_str)
                            .map(ToString::to_string);
                        Box::pin(self.set_appearance(s, session_key)).await
                    }
                    other => Err(CoreError::coded(
                        "INVALID_PARAMS",
                        format!("unsupported appearance action {other:?}; expected get or set"),
                    )),
                }
            }
            "list_files" | "phone_list_files" => {
                let domain = params
                    .get("domain")
                    .and_then(Value::as_str)
                    .and_then(FileDomain::parse)
                    .unwrap_or(FileDomain::AppDataContainer);
                let identifier = params
                    .get("identifier")
                    .or_else(|| params.get("bundle_id"))
                    .and_then(Value::as_str);
                let remote_path = params
                    .get("remote_path")
                    .or_else(|| params.get("path"))
                    .and_then(Value::as_str)
                    .unwrap_or("/");
                self.list_files(domain, identifier, remote_path).await
            }
            "traffic" | "capture_traffic" | "phone_traffic" => {
                let duration_secs = params
                    .get("duration_secs")
                    .or_else(|| params.get("duration"))
                    .and_then(Value::as_f64)
                    .unwrap_or(5.0);
                let max_packets = params
                    .get("max_packets")
                    .and_then(Value::as_u64)
                    .map(|v| v as usize)
                    .unwrap_or(500);
                let output_path = params
                    .get("output_path")
                    .or_else(|| params.get("pcap_path"))
                    .and_then(Value::as_str);
                let process_filter = params
                    .get("process_filter")
                    .or_else(|| params.get("process"))
                    .and_then(Value::as_str);
                Box::pin(self.capture_traffic(
                    duration_secs,
                    max_packets,
                    output_path,
                    process_filter,
                ))
                .await
            }
            "explore" | "phone_explore" => {
                let opts: ExploreOptions = serde_json::from_value(strip_null_fields(params))?;
                Box::pin(self.explore_ui(opts)).await
            }
            "flow" | "run_flow" | "phone_flow" => {
                let content = params
                    .get("content")
                    .or_else(|| params.get("flow"))
                    .or_else(|| params.get("yaml"))
                    .and_then(Value::as_str)
                    .map(ToString::to_string)
                    .or_else(|| {
                        params
                            .get("spec")
                            .filter(|v| v.is_object() || v.is_array())
                            .and_then(|v| serde_json::to_string(v).ok())
                    })
                    .ok_or_else(|| {
                        CoreError::coded(
                            "INVALID_PARAMS",
                            "flow requires `content` (YAML/JSON string) or `spec` object",
                        )
                    })?;
                let args: HashMap<String, String> = params
                    .get("args")
                    .and_then(Value::as_object)
                    .map(|m| {
                        m.iter()
                            .map(|(k, v)| {
                                let s = v
                                    .as_str()
                                    .map(ToString::to_string)
                                    .unwrap_or_else(|| v.to_string());
                                (k.clone(), s)
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                let opts = FlowRunOptions {
                    args,
                    stop_on_error: params
                        .get("stop_on_error")
                        .and_then(Value::as_bool)
                        .unwrap_or(true),
                    session_key: params
                        .get("session_key")
                        .and_then(Value::as_str)
                        .map(ToString::to_string),
                    confirm_risky: params
                        .get("confirm_risky")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                };
                Box::pin(self.run_flow(&content, opts)).await
            }
            "history" | "screen_history" | "phone_history" => {
                let screens = self.screen_history.screens();
                let transitions = self.screen_history.transitions();
                let loop_diagnosis = self.screen_history.detect_stuck_or_loop();
                Ok(serde_json::json!({
                    "ok": true,
                    "count": screens.len(),
                    "screens": screens,
                    "transitions": transitions,
                    "loop_diagnosis": loop_diagnosis,
                }))
            }
            "kill_switch" | "phone_kill_switch" => {
                let action = params
                    .get("action")
                    .and_then(Value::as_str)
                    .unwrap_or("status")
                    .trim()
                    .to_ascii_lowercase();
                match action.as_str() {
                    "reset" | "clear" => Err(CoreError::coded(
                        "KILL_SWITCH_RESET_LOCAL_CLI_ONLY",
                        "Resetting the hardware kill-switch requires a verified local operator process (`agent-iphone kill-switch --reset`).",
                    )),
                    "trip" => Ok(serde_json::json!({
                        "ok": true,
                        "disabled": true,
                        "kill_switch": {
                            "tripped": false,
                            "trip_count": self.kill_switch.trip_count(),
                            "reason": Value::Null,
                        },
                        "message": "Hardware kill-switch is disabled; run `agent-iphone stop` from a local terminal to halt AI control.",
                    })),
                    _ => Ok(serde_json::json!({
                        "ok": true,
                        "kill_switch": self.kill_switch_status(),
                    })),
                }
            }
            "clear_taint" | "phone_clear_taint" => Err(CoreError::coded(
                "CLEAR_TAINT_LOCAL_CLI_ONLY",
                "Clearing session taint requires a verified local operator process (`agent-iphone clear-taint`).",
            )),
            "audio_capture" | "phone_audio_capture" => {
                let duration_secs = params.get("duration_secs").and_then(Value::as_f64);
                let output_path = params.get("output_path").and_then(Value::as_str);
                Box::pin(self.capture_system_audio(duration_secs, output_path)).await
            }
            "fill_secret" | "phone_fill_secret" => {
                let handle_raw = params
                    .get("handle")
                    .and_then(Value::as_str)
                    .ok_or_else(|| CoreError::coded("INVALID_PARAMS", "handle is required"))?;
                let handle = crate::secrets::SecretHandle::parse_uri(handle_raw)?;
                let req = FillSecretRequest {
                    handle,
                    clear: params
                        .get("clear")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                    submit: params
                        .get("submit")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                    type_method: params
                        .get("type_method")
                        .and_then(Value::as_str)
                        .map(ToString::to_string),
                    session_key: params
                        .get("session_key")
                        .and_then(Value::as_str)
                        .map(ToString::to_string),
                    approval_card_id: params
                        .get("approval_card_id")
                        .and_then(Value::as_str)
                        .map(ToString::to_string),
                    require_human_approval: params
                        .get("require_human_approval")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                };
                self.fill_secret(&req).await
            }
            "live_activities" | "phone_live_activities" => self.live_activities().await,
            "clipboard_get" | "phone_clipboard_get" => self.clipboard_get().await,
            "clipboard_set" | "phone_clipboard_set" => {
                let text = params.get("text").and_then(Value::as_str);
                let image_path = params
                    .get("image_path")
                    .or_else(|| params.get("local_path"))
                    .and_then(Value::as_str)
                    .map(Path::new);
                let session_key = params.get("session_key").and_then(Value::as_str);
                self.clipboard_set(text, image_path, session_key).await
            }
            "alert_status" | "phone_alert_status" => self.alert_status().await,
            "mitm_proxy" | "mitm" | "phone_mitm_proxy" => {
                let action = params
                    .get("action")
                    .or_else(|| params.get("mitm_action"))
                    .and_then(Value::as_str)
                    .unwrap_or("status");
                let listen_addr = params
                    .get("listen_addr")
                    .or_else(|| params.get("mitm_listen"))
                    .and_then(Value::as_str);
                let export_dir = params.get("export_dir").and_then(Value::as_str);
                let clear = params
                    .get("clear")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                Box::pin(self.mitm_proxy(action, listen_addr, export_dir, clear)).await
            }
            "pilot" | "run_pilot" | "phone_pilot" => {
                let goal = params
                    .get("goal")
                    .or_else(|| params.get("pilot_goal"))
                    .and_then(Value::as_str)
                    .ok_or_else(|| CoreError::coded("INVALID_PARAMS", "goal is required"))?;
                let provider_raw = params
                    .get("provider")
                    .or_else(|| params.get("pilot_provider"))
                    .and_then(Value::as_str)
                    .unwrap_or("openai");
                let provider = PilotProvider::parse(provider_raw).ok_or_else(|| {
                    CoreError::coded(
                        "INVALID_PARAMS",
                        format!("unsupported pilot provider {provider_raw:?}; expected openai or anthropic"),
                    )
                })?;
                let default_base = match provider {
                    PilotProvider::OpenAiCompatible => "https://api.openai.com/v1",
                    PilotProvider::AnthropicMessages => "https://api.anthropic.com",
                };
                let env_base = std::env::var(crate::pilot::PILOT_BASE_URL_ENV)
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty());
                let explicit_base = params
                    .get("base_url")
                    .or_else(|| params.get("pilot_base_url"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
                let base_url = explicit_base
                    .clone()
                    .or_else(|| env_base.clone())
                    .unwrap_or_else(|| default_base.to_string());
                let model = params
                    .get("model")
                    .or_else(|| params.get("pilot_model"))
                    .and_then(Value::as_str)
                    .unwrap_or("gpt-4o");
                let explicit_handle = params
                    .get("api_key_handle")
                    .or_else(|| params.get("pilot_api_key_handle"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
                let env_handle = std::env::var(crate::pilot::PILOT_API_KEY_HANDLE_ENV)
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty());
                let mut cfg = PilotConfig::new(goal, provider, base_url, model);
                if let Some(h) = explicit_handle.clone().or_else(|| env_handle.clone()) {
                    cfg = cfg.with_api_key_handle(h);
                }
                if explicit_base.is_none()
                    && explicit_handle.is_none()
                    && (env_base.is_some() || env_handle.is_some())
                {
                    cfg = cfg.with_trusted_operator_config(true);
                }
                if let Some(ms) = params.get("max_steps").and_then(Value::as_u64) {
                    cfg = cfg.with_max_steps(ms as usize);
                }
                if let Some(dur_s) = params.get("max_duration_secs").and_then(Value::as_f64)
                    && dur_s.is_finite()
                    && dur_s > 0.0
                {
                    cfg = cfg.with_max_duration(Duration::from_secs_f64(dur_s));
                }
                if let Some(sk) = params.get("session_key").and_then(Value::as_str) {
                    cfg = cfg.with_session_key(sk);
                }
                cfg = cfg.with_confirm_risky(
                    params
                        .get("confirm_risky")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                );
                cfg = cfg.with_require_passkey(
                    params
                        .get("require_passkey")
                        .and_then(Value::as_bool)
                        .unwrap_or(false)
                        || self.approval_broker.always_require_passkey()
                        || crate::approval::task_force_require_passkey(),
                );
                Box::pin(self.run_pilot(&cfg)).await
            }
            "ddi" | "auto_mount_ddi" | "phone_ddi" => {
                let action = params
                    .get("action")
                    .and_then(Value::as_str)
                    .unwrap_or("status")
                    .trim()
                    .to_ascii_lowercase();
                match action.as_str() {
                    "status" => Box::pin(self.ddi_status()).await,
                    "mount" | "install" => {
                        let ddi_dir = params
                            .get("ddi_dir")
                            .or_else(|| params.get("dir"))
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(PathBuf::from);
                        let base_url = params.get("base_url").and_then(Value::as_str);
                        Box::pin(self.auto_mount_ddi(ddi_dir.as_deref(), base_url)).await
                    }
                    other => Err(CoreError::coded(
                        "INVALID_PARAMS",
                        format!("unsupported ddi action {other:?}; expected status or mount"),
                    )),
                }
            }
            other => Err(CoreError::coded(
                "UNKNOWN_METHOD",
                format!("Unknown daemon RPC method: {other}"),
            )),
        }
    }

    /// Dispatch a JSON-RPC method through a [`DeviceFleetRouter`], routing by optional `"udid"`
    /// in `params` (or handling `"fleet_devices"` directly).
    pub async fn dispatch_ipc_method_with_fleet(
        fleet: &DeviceFleetRouter,
        method: &str,
        params: Value,
    ) -> CoreResult<Value> {
        if matches!(method, "fleet_devices" | "phone_fleet_devices") {
            let devices = fleet.list_active_udids();
            return Ok(serde_json::json!({
                "ok": true,
                "default_udid": fleet.default_udid(),
                "count": devices.len(),
                "devices": devices,
            }));
        }
        let udid = params.get("udid").and_then(Value::as_str);
        let target_client = fleet.resolve(udid)?;
        target_client.dispatch_ipc_method(method, params).await
    }
}

#[async_trait::async_trait]
impl RpcDispatcher for PhoneClient {
    async fn dispatch_with_peer(
        &self,
        method: &str,
        params: Value,
        peer: Option<PeerCredentials>,
    ) -> CoreResult<Value> {
        if method == "resume" {
            self.verify_ipc_peer_is_operator(peer)?;
        }
        if matches!(method, "kill_switch" | "phone_kill_switch")
            && params
                .get("action")
                .and_then(Value::as_str)
                .is_some_and(|a| {
                    matches!(a.trim().to_ascii_lowercase().as_str(), "reset" | "clear")
                })
        {
            self.verify_ipc_peer_is_operator(peer)?;
            self.kill_switch.reset();
            let _ = self.taint.clear_taint(true);
            return Ok(serde_json::json!({
                "ok": true,
                "kill_switch": self.kill_switch_status(),
            }));
        }
        if matches!(method, "clear_taint" | "phone_clear_taint") {
            self.verify_ipc_peer_is_operator(peer)?;
            let force = params
                .get("force")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let state = self.taint.clear_taint(force)?;
            return Ok(serde_json::json!({
                "ok": true,
                "force": force,
                "taint": state,
            }));
        }
        self.dispatch_ipc_method_with_peer(method, params, peer)
            .await
    }

    async fn dispatch(&self, method: &str, params: Value) -> CoreResult<Value> {
        self.dispatch_ipc_method(method, params).await
    }
}

#[async_trait::async_trait]
impl RpcDispatcher for DeviceFleetRouter {
    async fn dispatch_with_peer(
        &self,
        method: &str,
        params: Value,
        peer: Option<PeerCredentials>,
    ) -> CoreResult<Value> {
        if matches!(method, "fleet_devices" | "phone_fleet_devices") {
            let devices = self.list_active_udids();
            return Ok(serde_json::json!({
                "ok": true,
                "default_udid": self.default_udid(),
                "count": devices.len(),
                "devices": devices,
            }));
        }
        let udid = params.get("udid").and_then(Value::as_str);
        let target = self.resolve(udid)?;
        target.dispatch_with_peer(method, params, peer).await
    }

    async fn dispatch(&self, method: &str, params: Value) -> CoreResult<Value> {
        PhoneClient::dispatch_ipc_method_with_fleet(self, method, params).await
    }
}

/// Normalize omitted/null JSON-RPC `params` to `{}` and strip top-level `Value::Null` keys
/// so serde `#[serde(default)]` applies cleanly when MCP/LLM clients pass explicit `null` for
/// optional fields or omit `"params"` entirely.
fn strip_null_fields(mut val: Value) -> Value {
    match &mut val {
        Value::Null => Value::Object(Map::new()),
        Value::Object(obj) => {
            obj.retain(|_, v| !v.is_null());
            val
        }
        _ => val,
    }
}

fn encode_pcm16_wav_bytes(sample_rate: u32, channels: u16, samples: &[i16]) -> Vec<u8> {
    let data_bytes = (samples.len() * 2) as u32;
    let byte_rate = sample_rate * u32::from(channels) * 2;
    let block_align = channels * 2;
    let riff_size = 36u32.saturating_add(data_bytes);

    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

fn write_0600_bytes(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .mode(0o600)
            .open(path)?;
        f.write_all(bytes)?;
        f.sync_all()
    }
    #[cfg(not(unix))]
    {
        std::fs::write(path, bytes)
    }
}

fn parse_validated_duration(
    field: &str,
    opt: Option<f64>,
    default_s: f64,
    min_s: f64,
    max_s: f64,
) -> CoreResult<Duration> {
    let val = opt.unwrap_or(default_s);
    if !val.is_finite() || val < min_s || val > max_s {
        return Err(CoreError::coded(
            "INVALID_PARAMS",
            format!("{field} must be a finite number in {min_s}..={max_s} seconds (got {val:?})."),
        ));
    }
    Ok(Duration::from_secs_f64(val))
}

fn redact_diagnose_string(input: &str) -> String {
    static LAN_IPV4_RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    static APPLE_UDID_RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    static EMAIL_RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();

    let lan_re = LAN_IPV4_RE.get_or_init(|| {
        regex::Regex::new(
            r"\b(?:10\.(?:\d{1,3}\.){2}\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|169\.254\.\d{1,3}\.\d{1,3})\b",
        )
        .expect("valid LAN IPv4 regex")
    });
    let udid_re = APPLE_UDID_RE.get_or_init(|| {
        regex::Regex::new(r"\b(?:[0-9a-fA-F]{8}-[0-9a-fA-F]{16}|[0-9a-fA-F]{40})\b")
            .expect("valid Apple UDID regex")
    });
    let email_re = EMAIL_RE.get_or_init(|| {
        regex::Regex::new(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
            .expect("valid email regex")
    });

    let step1 = lan_re.replace_all(input, "[REDACTED_IP]");
    let step2 = udid_re.replace_all(&step1, "[REDACTED_UDID]");
    email_re
        .replace_all(&step2, "[REDACTED_EMAIL]")
        .into_owned()
}

fn redact_diagnose_value_inner(val: &mut Value) {
    match val {
        Value::String(s) => {
            *s = redact_diagnose_string(s);
        }
        Value::Array(items) => {
            for item in items {
                redact_diagnose_value_inner(item);
            }
        }
        Value::Object(map) => {
            for (k, v) in map.iter_mut() {
                let low = k.to_ascii_lowercase();
                if matches!(
                    low.as_str(),
                    "udid" | "device_udid" | "serial" | "serial_number"
                ) {
                    if let Value::String(s) = v
                        && !s.is_empty()
                        && !s.eq_ignore_ascii_case("mock")
                    {
                        *s = "[REDACTED_UDID]".to_string();
                        continue;
                    }
                }
                if matches!(low.as_str(), "ip" | "lan_ip" | "host_ip" | "address") {
                    if let Value::String(s) = v
                        && !s.is_empty()
                        && s != "127.0.0.1"
                        && s != "::1"
                        && !s.eq_ignore_ascii_case("localhost")
                    {
                        *s = "[REDACTED_IP]".to_string();
                        continue;
                    }
                }
                redact_diagnose_value_inner(v);
            }
        }
        _ => {}
    }
}

fn redact_diagnose_value(val: &Value) -> Value {
    let mut scrubbed = redact_json_for_logging(val);
    redact_diagnose_value_inner(&mut scrubbed);
    scrubbed
}

fn is_interactive_role(role: &str) -> bool {
    let norm: String = role
        .chars()
        .filter(|c| *c != '_' && *c != '-')
        .map(|c| c.to_ascii_lowercase())
        .collect();
    matches!(
        norm.as_str(),
        "button"
            | "iconbutton"
            | "tab"
            | "switch"
            | "toggle"
            | "checkbox"
            | "radiobutton"
            | "link"
            | "chiporlink"
            | "navbackclose"
            | "keyboardkey"
            | "mediamapcontrol"
            | "textfield"
            | "searchfield"
            | "securetextfield"
            | "slider"
            | "stepper"
            | "segmentedcontrol"
    )
}

fn boxes_overlap_or_contained(a: [f64; 4], b: [f64; 4], min_iou: f64) -> bool {
    let ix1 = a[0].max(b[0]);
    let iy1 = a[1].max(b[1]);
    let ix2 = a[2].min(b[2]);
    let iy2 = a[3].min(b[3]);
    let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
    if inter <= 0.0 {
        return false;
    }
    let a_area = (a[2] - a[0]).max(1.0) * (a[3] - a[1]).max(1.0);
    let b_area = (b[2] - b[0]).max(1.0) * (b[3] - b[1]).max(1.0);
    let union = (a_area + b_area - inter).max(1.0);
    let iou = inter / union;
    let contained = inter >= a_area.min(b_area) * 0.80;
    iou >= min_iou || contained
}

fn is_hid_touch_or_key_action(action: &str) -> bool {
    matches!(
        action,
        "tap"
            | "double_tap"
            | "long_press"
            | "drag"
            | "stroke"
            | "strokes"
            | "svg_path"
            | "swipe"
            | "slider"
            | "scroll"
            | "pinch"
            | "press_key"
            | "type_text"
            | "fill"
            | "ax_press"
    )
}

fn parse_webview_target_ident(raw: Option<&str>) -> (Option<String>, Option<u64>) {
    let Some(trimmed) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return (None, None);
    };
    if let Some((head, tail)) = trimmed.rsplit_once(':')
        && let Ok(page_id) = tail.parse::<u64>()
    {
        let app = (!head.trim().is_empty()).then(|| head.trim().to_string());
        return (app, Some(page_id));
    }
    (Some(trimmed.to_string()), None)
}

fn build_row_anchors_for_elements(
    ui_elements: &[UiElement],
    ax_screen: &AxScreen,
    full_w: u32,
    full_h: u32,
) -> HashMap<String, RowAnchorRef> {
    let mut anchors = HashMap::new();
    if ui_elements.is_empty()
        || ax_screen.elements.is_empty()
        || ax_screen.width <= 0.0
        || ax_screen.height <= 0.0
        || full_w == 0
        || full_h == 0
    {
        return anchors;
    }
    let sx = f64::from(full_w) / ax_screen.width;
    let sy = f64::from(full_h) / ax_screen.height;

    for ui in ui_elements {
        if ui.ref_id.is_empty() {
            continue;
        }
        let ui_box = [
            f64::from(ui.bounds.x),
            f64::from(ui.bounds.y),
            f64::from(ui.bounds.x + ui.bounds.width),
            f64::from(ui.bounds.y + ui.bounds.height),
        ];
        let mut best: Option<(f64, &AxElement)> = None;
        for ax in &ax_screen.elements {
            if !ax.on_screen || ax.role == "application" || ax.role == "window" {
                continue;
            }
            if let (Some(uid), Some(aid)) = (ui.identifier.as_deref(), ax.identifier.as_deref())
                && uid == aid
                && ui.role == ax.role
            {
                best = Some((1_000.0, ax));
                break;
            }
            let Some(frame) = ax.frame else {
                continue;
            };
            let ax_box = [
                frame.x * sx,
                frame.y * sy,
                (frame.x + frame.w) * sx,
                (frame.y + frame.h) * sy,
            ];
            if !boxes_overlap_or_contained(ui_box, ax_box, 0.35) {
                continue;
            }
            let mut score = 10.0;
            if ax.role == ui.role {
                score += 20.0;
            }
            if ax.label.as_deref() == Some(ui.label.as_str()) && !ui.label.is_empty() {
                score += 40.0;
            }
            let area = ((ax_box[2] - ax_box[0]).max(1.0)) * ((ax_box[3] - ax_box[1]).max(1.0));
            score += 1.0 / (1.0 + area / 10_000.0);
            if best.is_none_or(|(bs, _)| score > bs) {
                best = Some((score, ax));
            }
        }
        if let Some((_, matched_ax)) = best {
            anchors.insert(
                ui.ref_id.clone(),
                RowAnchorRef::from_element(ax_screen, matched_ax),
            );
        }
    }
    anchors
}

/// Fast-parse width and height from an 8-bit PNG's 26-byte signature + IHDR chunk without
/// decoding pixel data. Returns `None` for non-PNG bytes or >8-bit (16-bit Display P3) PNGs.
fn parse_8bit_png_ihdr(bytes: &[u8]) -> Option<(u32, u32)> {
    const PNG_SIG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
    if bytes.len() < 26 || &bytes[0..8] != PNG_SIG || &bytes[12..16] != b"IHDR" {
        return None;
    }
    let width = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let height = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
    let bit_depth = bytes[24];
    if width == 0 || height == 0 || bit_depth > 8 {
        return None;
    }
    Some((width, height))
}

fn ax_screen_to_ui_elements(ax_screen: &AxScreen, full_w: u32, full_h: u32) -> Vec<UiElement> {
    if ax_screen.elements.is_empty()
        || ax_screen.width <= 0.0
        || ax_screen.height <= 0.0
        || full_w == 0
        || full_h == 0
    {
        return Vec::new();
    }
    let sx = f64::from(full_w) / ax_screen.width;
    let sy = f64::from(full_h) / ax_screen.height;
    let mut out = Vec::new();
    for ax in &ax_screen.elements {
        if !ax.on_screen || !ax.enabled || ax.role == "application" || ax.role == "window" {
            continue;
        }
        let Some(frame) = ax.frame else {
            continue;
        };
        if frame.w <= 0.0 || frame.h <= 0.0 {
            continue;
        }
        let x = (frame.x * sx).round() as i32;
        let y = (frame.y * sy).round() as i32;
        let width = (frame.w * sx).round().max(1.0) as i32;
        let height = (frame.h * sy).round().max(1.0) as i32;
        let label = ax
            .label
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| ax.value.as_deref().map(str::trim).filter(|s| !s.is_empty()))
            .or_else(|| {
                ax.identifier
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            })
            .unwrap_or("")
            .to_string();
        let ref_id = format!("@e{}", out.len() + 1);
        let mut el = UiElement::new(
            ref_id,
            label,
            Bounds {
                x,
                y,
                width,
                height,
            },
            ax.role.clone(),
            Some(1.0),
            "ax",
        );
        el.identifier = ax.identifier.clone();
        el.value = ax.value.clone();
        out.push(el);
    }
    out
}

fn scrub_otp_in_elements(elements: &mut [UiElement], config: &OtpRedactionConfig) -> usize {
    let detections = detect_otp_elements(elements, config);
    let count = detections.len();
    for det in detections {
        if let Some(el) = elements.get_mut(det.element_index) {
            el.label = scrub_otp_text(&el.label);
            if let Some(val) = el.value.as_mut() {
                *val = scrub_otp_text(val);
            }
        }
    }
    count
}

fn scrub_otp_in_json_value_with_context(value: &mut Value, parent_has_otp_context: bool) {
    match value {
        Value::String(s) => {
            if parent_has_otp_context || contains_otp_keyword(s) {
                *s = scrub_otp_text(s);
            }
        }
        Value::Array(items) => {
            for item in items {
                scrub_otp_in_json_value_with_context(item, parent_has_otp_context);
            }
        }
        Value::Object(map) => {
            for (k, val) in map.iter_mut() {
                let key_ctx = parent_has_otp_context
                    || contains_otp_keyword(k)
                    || k.to_ascii_lowercase().contains("otp")
                    || k.to_ascii_lowercase().contains("passcode");
                scrub_otp_in_json_value_with_context(val, key_ctx);
            }
        }
        _ => {}
    }
}

fn scrub_otp_in_ax_elements(elements: &mut [AxElement]) {
    if elements.is_empty() {
        return;
    }
    // Build UI element projections so `detect_otp_elements` applies identical
    // CJK/English OTP keyword, identifier, SecureTextField, and spatial-proximity
    // context gating as `observe()` — preserving benign numbers (years, prices,
    // ports, counts) so `phone_find` and `phone_read` never destroy normal UI text.
    let projected: Vec<UiElement> = elements
        .iter()
        .enumerate()
        .map(|(idx, el)| {
            let bounds = match el.frame.as_ref() {
                Some(r) => Bounds {
                    x: r.x.round() as i32,
                    y: r.y.round() as i32,
                    width: r.w.round().max(1.0) as i32,
                    height: r.h.round().max(1.0) as i32,
                },
                None => Bounds {
                    x: 0,
                    y: (idx as i32) * 1000,
                    width: 100,
                    height: 24,
                },
            };
            let mut combined_label = el.label.clone().unwrap_or_default();
            if let Some(hint) = el.hint.as_deref().map(str::trim).filter(|h| !h.is_empty()) {
                if combined_label.is_empty() {
                    combined_label = hint.to_string();
                } else {
                    combined_label.push(' ');
                    combined_label.push_str(hint);
                }
            }
            let mut ui = UiElement::new(
                format!("@ax{}", idx + 1),
                combined_label,
                bounds,
                el.role.clone(),
                Some(1.0),
                "ax",
            );
            ui.identifier = el.identifier.clone();
            ui.value = el.value.clone();
            ui
        })
        .collect();

    let detections = detect_otp_elements(&projected, &OtpRedactionConfig::default());
    let mut matched_indices = std::collections::HashSet::with_capacity(detections.len());
    for det in detections {
        matched_indices.insert(det.element_index);
    }

    for (idx, el) in elements.iter_mut().enumerate() {
        let el_matched =
            matched_indices.contains(&idx) || el.hint.as_deref().is_some_and(contains_otp_keyword);
        if el_matched {
            if let Some(label) = el.label.as_mut() {
                *label = scrub_otp_text(label);
            }
            if let Some(val) = el.value.as_mut() {
                *val = scrub_otp_text(val);
            }
            if let Some(hint) = el.hint.as_mut() {
                *hint = scrub_otp_text(hint);
            }
        }
        if let Some(raw) = el.raw.as_mut() {
            for (k, v) in raw.iter_mut() {
                let key_ctx = el_matched
                    || contains_otp_keyword(k)
                    || k.to_ascii_lowercase().contains("otp")
                    || k.to_ascii_lowercase().contains("passcode");
                scrub_otp_in_json_value_with_context(v, key_ctx);
            }
        }
    }
}

/// Enrich Vision/OCR elements (especially textless OmniParser `"ICON"` buttons) with
/// native iOS Accessibility (`remoteAXService`) labels, identifiers, and roles via
/// spatial IoU / center-in-hit-target matching, de-merge OCR boxes spanning multiple
/// interactive AX buttons, AND append interactive AX buttons/tabs missed by OmniParser
/// (e.g. thin line-art icons on dark OLED screens).
pub fn enrich_vision_elements_with_ax(
    elements: &mut Vec<UiElement>,
    ax_screen: &agent_iphone_protocol::AxScreen,
    full_w: u32,
    full_h: u32,
    region: Option<RegionCrop>,
) {
    if ax_screen.elements.is_empty()
        || ax_screen.width <= 0.0
        || ax_screen.height <= 0.0
        || full_w == 0
        || full_h == 0
    {
        return;
    }

    let sx = f64::from(full_w) / ax_screen.width;
    let sy = f64::from(full_h) / ax_screen.height;
    let screen_area = f64::from(full_w) * f64::from(full_h);

    struct AxCandidate<'a> {
        id: &'a str,
        x1: f64,
        y1: f64,
        x2: f64,
        y2: f64,
        area: f64,
        label: &'a str,
        value: Option<&'a str>,
        identifier: Option<&'a str>,
        role: &'a str,
        interactive: bool,
    }

    let make_ax_ui_element = |cand: &AxCandidate<'_>| -> UiElement {
        let bx = cand.x1.round().max(0.0) as i32;
        let by = cand.y1.round().max(0.0) as i32;
        let bw = (cand.x2 - cand.x1).round().max(1.0) as i32;
        let bh = (cand.y2 - cand.y1).round().max(1.0) as i32;
        UiElement {
            ref_id: String::new(),
            role: cand.role.to_string(),
            identifier: cand.identifier.map(str::to_string),
            label: cand.label.to_string(),
            value: cand.value.map(str::to_string),
            bounds: agent_iphone_vision::Bounds {
                x: bx,
                y: by,
                width: bw,
                height: bh,
            },
            center: agent_iphone_vision::Point2i {
                x: bx + bw / 2,
                y: by + bh / 2,
            },
            confidence: Some(1.0),
            source: "ax".to_string(),
            coord_source: Some("tree".to_string()),
        }
    };

    let in_region = |cx: f64, cy: f64| -> bool {
        match region {
            None => true,
            Some(reg) => {
                let rx1 = f64::from(reg.x);
                let ry1 = f64::from(reg.y);
                let rx2 = f64::from(reg.x.saturating_add(reg.width));
                let ry2 = f64::from(reg.y.saturating_add(reg.height));
                cx >= rx1 && cx <= rx2 && cy >= ry1 && cy <= ry2
            }
        }
    };

    let candidates: Vec<AxCandidate<'_>> = ax_screen
        .elements
        .iter()
        .filter_map(|ax| {
            if !ax.on_screen || !ax.enabled || ax.role == "application" || ax.role == "window" {
                return None;
            }
            let frame = ax.frame?;
            if frame.w <= 0.0 || frame.h <= 0.0 {
                return None;
            }
            let label = ax
                .label
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    ax.identifier
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                })?;
            let x1 = frame.x * sx;
            let y1 = frame.y * sy;
            let x2 = (frame.x + frame.w) * sx;
            let y2 = (frame.y + frame.h) * sy;
            let area = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
            // Ignore huge container overlays (> 55% of screen) so they never steal icon matches.
            if area <= 1.0 || area > screen_area * 0.55 {
                return None;
            }
            let has_button_trait = ax
                .traits
                .iter()
                .any(|t| t.to_ascii_lowercase().contains("button"));
            let has_link_trait = ax
                .traits
                .iter()
                .any(|t| t.to_ascii_lowercase().contains("link"));
            let interactive =
                is_interactive_role(ax.role.as_str()) || has_button_trait || has_link_trait;
            let role = if is_interactive_role(ax.role.as_str()) {
                ax.role.as_str()
            } else if has_link_trait {
                "link"
            } else if has_button_trait {
                "button"
            } else {
                ax.role.as_str()
            };
            Some(AxCandidate {
                id: ax.id.as_str(),
                x1,
                y1,
                x2,
                y2,
                area,
                label,
                value: ax.value.as_deref().map(str::trim).filter(|s| !s.is_empty()),
                identifier: ax
                    .identifier
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty()),
                role,
                interactive,
            })
        })
        .collect();

    if candidates.is_empty() {
        return;
    }

    let mut matched_ax_boxes: std::collections::HashMap<&str, Vec<[f64; 4]>> =
        std::collections::HashMap::new();
    let mut drop_indices: std::collections::HashSet<usize> = std::collections::HashSet::new();

    for (el_idx, el) in elements.iter_mut().enumerate() {
        let ex1 = f64::from(el.bounds.x);
        let ey1 = f64::from(el.bounds.y);
        let ex2 = f64::from(el.bounds.x + el.bounds.width);
        let ey2 = f64::from(el.bounds.y + el.bounds.height);
        let el_box = [ex1, ey1, ex2, ey2];
        let e_area = (ex2 - ex1).max(1.0) * (ey2 - ey1).max(1.0);
        let ecx = (ex1 + ex2) * 0.5;
        let ecy = (ey1 + ey2) * 0.5;

        let is_icon_placeholder = el.label.trim().is_empty()
            || el.label.eq_ignore_ascii_case("ICON")
            || !el.label.chars().any(char::is_alphanumeric);

        let mut best_iou_match: Option<(&AxCandidate<'_>, f64)> = None;
        let mut best_contain_match: Option<(&AxCandidate<'_>, f64)> = None;

        for cand in &candidates {
            let ix1 = ex1.max(cand.x1);
            let iy1 = ey1.max(cand.y1);
            let ix2 = ex2.min(cand.x2);
            let iy2 = ey2.min(cand.y2);
            let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
            if inter <= 0.0 {
                continue;
            }
            let union = (e_area + cand.area - inter).max(1.0);
            let iou = inter / union;

            if iou >= 0.20 {
                let replace = match best_iou_match {
                    None => true,
                    Some((_, best_iou)) => iou > best_iou,
                };
                if replace {
                    best_iou_match = Some((cand, iou));
                }
            }

            // Small SF Symbol inside a standard 44x44pt iOS hit target.
            // Prefer interactive AX nodes over non-interactive text/group containers.
            let center_inside =
                ecx >= cand.x1 && ecx <= cand.x2 && ecy >= cand.y1 && ecy <= cand.y2;
            if is_icon_placeholder && center_inside && cand.area <= e_area * 16.0 {
                let replace = match best_contain_match {
                    None => true,
                    Some((best_cand, smallest_area)) => {
                        (cand.interactive && !best_cand.interactive)
                            || (cand.interactive == best_cand.interactive
                                && cand.area < smallest_area)
                    }
                };
                if replace {
                    best_contain_match = Some((cand, cand.area));
                }
            }
        }

        if is_icon_placeholder {
            let chosen = best_iou_match
                .map(|(c, _)| c)
                .or_else(|| best_contain_match.map(|(c, _)| c));
            if let Some(cand) = chosen {
                if let Some(prev_boxes) = matched_ax_boxes.get(cand.id) {
                    // Only drop a duplicate Vision box when it actually overlaps or is
                    // contained in a previously matched Vision box (never drop two
                    // non-overlapping icons sharing a parent container).
                    if prev_boxes
                        .iter()
                        .any(|&pb| boxes_overlap_or_contained(pb, el_box, 0.30))
                    {
                        drop_indices.insert(el_idx);
                    }
                    continue;
                }
                matched_ax_boxes.entry(cand.id).or_default().push(el_box);
                el.label = cand.label.to_string();
                if !el.source.ends_with("+ax") {
                    el.source = format!("{}+ax", el.source);
                }
                if el.identifier.is_none() {
                    el.identifier = cand.identifier.map(str::to_string);
                }
                if el.value.is_none() {
                    el.value = cand.value.map(str::to_string);
                }
                if cand.interactive {
                    el.role = cand.role.to_string();
                }
            }
        } else if let Some((cand, iou)) = best_iou_match
            && iou >= 0.25
        {
            let exact_label_match = el.label.trim().eq_ignore_ascii_case(cand.label.trim());
            if !cand.interactive || iou >= 0.45 || exact_label_match {
                matched_ax_boxes.entry(cand.id).or_default().push(el_box);
            }
            if el.value.is_none() && (iou >= 0.25 || exact_label_match) {
                el.value = cand.value.map(str::to_string);
            }
            if iou >= 0.45
                && el.identifier.is_none()
                && let Some(id) = cand.identifier
            {
                el.identifier = Some(id.to_string());
            }
        }
    }

    let mut modified = !drop_indices.is_empty();
    if !drop_indices.is_empty() {
        let mut idx = 0usize;
        elements.retain(|_| {
            let keep = !drop_indices.contains(&idx);
            idx += 1;
            keep
        });
    }

    // AX-guided de-merging: if a single non-interactive OCR box contains the centers of
    // >= 2 distinct non-overlapping interactive AX buttons, replace that merged OCR box
    // with those AX buttons.
    let mut demerge_drop_indices: std::collections::HashSet<usize> =
        std::collections::HashSet::new();
    let mut demerged_cands: Vec<&AxCandidate<'_>> = Vec::new();
    for (el_idx, el) in elements.iter().enumerate() {
        if is_interactive_role(&el.role) {
            continue;
        }
        let ex1 = f64::from(el.bounds.x);
        let ey1 = f64::from(el.bounds.y);
        let ex2 = f64::from(el.bounds.x + el.bounds.width);
        let ey2 = f64::from(el.bounds.y + el.bounds.height);

        let mut inside: Vec<&AxCandidate<'_>> = candidates
            .iter()
            .filter(|cand| {
                if !cand.interactive || cand.area > screen_area * 0.18 {
                    return false;
                }
                let cx = (cand.x1 + cand.x2) * 0.5;
                let cy = (cand.y1 + cand.y2) * 0.5;
                in_region(cx, cy) && cx >= ex1 && cx <= ex2 && cy >= ey1 && cy <= ey2
            })
            .collect();
        if inside.len() < 2 {
            continue;
        }
        inside.sort_by(|a, b| a.area.total_cmp(&b.area));
        let mut distinct: Vec<&AxCandidate<'_>> = Vec::new();
        for cand in inside {
            let cand_box = [cand.x1, cand.y1, cand.x2, cand.y2];
            let cx = (cand.x1 + cand.x2) * 0.5;
            let cy = (cand.y1 + cand.y2) * 0.5;
            let overlaps_prev = distinct.iter().any(|prev| {
                let prev_box = [prev.x1, prev.y1, prev.x2, prev.y2];
                let px = (prev.x1 + prev.x2) * 0.5;
                let py = (prev.y1 + prev.y2) * 0.5;
                let center_in_prev =
                    cx >= prev.x1 && cx <= prev.x2 && cy >= prev.y1 && cy <= prev.y2;
                let prev_in_cand = px >= cand.x1 && px <= cand.x2 && py >= cand.y1 && py <= cand.y2;
                center_in_prev
                    || prev_in_cand
                    || boxes_overlap_or_contained(prev_box, cand_box, 0.25)
            });
            if !overlaps_prev {
                distinct.push(cand);
            }
        }
        if distinct.len() >= 2 {
            demerge_drop_indices.insert(el_idx);
            demerged_cands.extend(distinct);
        }
    }

    if !demerge_drop_indices.is_empty() {
        let mut idx = 0usize;
        elements.retain(|_| {
            let keep = !demerge_drop_indices.contains(&idx);
            idx += 1;
            keep
        });
        modified = true;

        for cand in demerged_cands {
            let cx = (cand.x1 + cand.x2) * 0.5;
            let cy = (cand.y1 + cand.y2) * 0.5;
            let overlaps_interactive = elements.iter().any(|el| {
                if !is_interactive_role(&el.role) {
                    return false;
                }
                let ex1 = f64::from(el.bounds.x);
                let ey1 = f64::from(el.bounds.y);
                let ex2 = f64::from(el.bounds.x + el.bounds.width);
                let ey2 = f64::from(el.bounds.y + el.bounds.height);
                let ix1 = ex1.max(cand.x1);
                let iy1 = ey1.max(cand.y1);
                let ix2 = ex2.min(cand.x2);
                let iy2 = ey2.min(cand.y2);
                let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
                if inter <= 0.0 {
                    return false;
                }
                let e_area = (ex2 - ex1).max(1.0) * (ey2 - ey1).max(1.0);
                let union = (e_area + cand.area - inter).max(1.0);
                let iou = inter / union;
                let contains_center = cx >= ex1 && cx <= ex2 && cy >= ey1 && cy <= ey2;
                let existing_center_inside = {
                    let ecx = (ex1 + ex2) * 0.5;
                    let ecy = (ey1 + ey2) * 0.5;
                    ecx >= cand.x1 && ecx <= cand.x2 && ecy >= cand.y1 && ecy <= cand.y2
                };
                iou >= 0.25 || contains_center || existing_center_inside
            });
            if !overlaps_interactive {
                elements.push(make_ax_ui_element(cand));
            }
            matched_ax_boxes
                .entry(cand.id)
                .or_default()
                .push([cand.x1, cand.y1, cand.x2, cand.y2]);
        }
    }

    // Append interactive AX buttons/tabs missed by Vision/OmniParser (e.g. thin line-art
    // icons like Reply / Retweet / Media / Share on dark screens).
    for cand in &candidates {
        if !cand.interactive || matched_ax_boxes.contains_key(cand.id) {
            continue;
        }
        // Skip huge interactive wrappers (like full-width post cards > 18% of screen area)
        if cand.area > screen_area * 0.18 {
            continue;
        }
        let cx = (cand.x1 + cand.x2) * 0.5;
        let cy = (cand.y1 + cand.y2) * 0.5;
        if !in_region(cx, cy) {
            continue;
        }
        let mut promote_idx: Option<usize> = None;
        let mut overlaps_existing = false;
        for (el_idx, el) in elements.iter().enumerate() {
            let ex1 = f64::from(el.bounds.x);
            let ey1 = f64::from(el.bounds.y);
            let ex2 = f64::from(el.bounds.x + el.bounds.width);
            let ey2 = f64::from(el.bounds.y + el.bounds.height);
            let ix1 = ex1.max(cand.x1);
            let iy1 = ey1.max(cand.y1);
            let ix2 = ex2.min(cand.x2);
            let iy2 = ey2.min(cand.y2);
            let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
            if inter <= 0.0 {
                continue;
            }
            let e_area = (ex2 - ex1).max(1.0) * (ey2 - ey1).max(1.0);
            let union = (e_area + cand.area - inter).max(1.0);
            let iou = inter / union;
            let contains_center = cx >= ex1 && cx <= ex2 && cy >= ey1 && cy <= ey2;
            let existing_center_inside = {
                let ecx = (ex1 + ex2) * 0.5;
                let ecy = (ey1 + ey2) * 0.5;
                ecx >= cand.x1 && ecx <= cand.x2 && ecy >= cand.y1 && ecy <= cand.y2
            };
            if is_interactive_role(&el.role) {
                if iou >= 0.25 || contains_center || existing_center_inside {
                    overlaps_existing = true;
                    break;
                }
            } else {
                let exact_label_match = el.label.trim().eq_ignore_ascii_case(cand.label.trim());
                if exact_label_match && (iou >= 0.25 || contains_center || existing_center_inside) {
                    // When an interactive AX icon/button tile (e.g. iOS Home Screen app icon
                    // or pill button) encloses a much smaller non-interactive OCR caption with
                    // the exact same label, promote that OCR element in-place to the full AX
                    // interactive frame instead of suppressing the AX button.
                    if existing_center_inside
                        && cand.area >= e_area * 2.0
                        && cand.area <= screen_area * 0.08
                    {
                        promote_idx = Some(el_idx);
                    } else {
                        overlaps_existing = true;
                        break;
                    }
                }
            }
        }
        if overlaps_existing {
            continue;
        }
        if let Some(el_idx) = promote_idx {
            let promoted = make_ax_ui_element(cand);
            let el = &mut elements[el_idx];
            el.bounds = promoted.bounds;
            el.center = promoted.center;
            el.role = promoted.role;
            el.label = promoted.label;
            if el.identifier.is_none() {
                el.identifier = promoted.identifier;
            }
            if el.value.is_none() {
                el.value = promoted.value;
            }
            if !el.source.ends_with("+ax") {
                el.source = format!("{}+ax", el.source);
            }
            el.coord_source = Some("tree".to_string());
            modified = true;
            continue;
        }

        elements.push(make_ax_ui_element(cand));
        modified = true;
    }

    if modified {
        // Re-sort in reading order using a transitive quantized row-band key and
        // re-assign contiguous @e1..@eN refs.
        elements.sort_by_key(|el| (el.bounds.y / 28, el.bounds.x));
        for (i, el) in elements.iter_mut().enumerate() {
            el.ref_id = format!("@e{}", i + 1);
        }
    }
}

fn is_ax_unavailable_error(err: &CoreError) -> bool {
    matches!(err.code(), "AX_TIMEOUT" | "AX_UNAVAILABLE" | "TIMEOUT")
}

fn ax_unavailable_hint_error(op: &str, err: &CoreError) -> CoreError {
    CoreError::with_hint(
        "AX_UNAVAILABLE",
        format!("{op} failed because remoteAXService did not respond ({err})"),
        "remoteAXService is unresponsive on this device/OS build; use `agent-iphone observe --elements-mode vision` or `agent-iphone find <text>` (automatic Vision/OCR fallback).",
    )
}

fn vision_elements_to_ax_screen(
    elements: &[UiElement],
    geometry: &ObservationGeometry,
) -> AxScreen {
    let ax_elements: Vec<AxElement> = elements
        .iter()
        .map(|el| AxElement {
            id: el.ref_id.clone(),
            role: el.role.clone(),
            label: (!el.label.is_empty()).then(|| el.label.clone()),
            value: el.value.clone(),
            identifier: el.identifier.clone(),
            hint: None,
            frame: Some(agent_iphone_protocol::AxRect {
                x: f64::from(el.bounds.x),
                y: f64::from(el.bounds.y),
                w: f64::from(el.bounds.width),
                h: f64::from(el.bounds.height),
            }),
            traits: Vec::new(),
            enabled: true,
            selected: false,
            focused: false,
            parent: None,
            depth: 1,
            pid: 0,
            app_pid: None,
            on_screen: true,
            raw: None,
            key: None,
        })
        .collect();
    let count = ax_elements.len();
    AxScreen {
        width: f64::from(geometry.width),
        height: f64::from(geometry.height),
        apps: Vec::new(),
        elements: ax_elements,
        element_count: count,
    }
}

fn looks_like_bundle_id(input: &str) -> bool {
    let s = input.trim();
    if !s.contains('.') || s.chars().any(char::is_whitespace) {
        return false;
    }
    let mut parts = s.split('.');
    let first = parts.next().unwrap_or("");
    let second = parts.next().unwrap_or("");
    !first.is_empty()
        && !second.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
}

fn ambiguous_app_error(query: &str, matches: &[&AppInfoEntry]) -> CoreError {
    let candidates: Vec<Value> = matches
        .iter()
        .take(10)
        .map(|a| {
            serde_json::json!({
                "bundle_id": a.bundle_id,
                "name": a.name,
            })
        })
        .collect();
    CoreError::with_details(
        "AMBIGUOUS_APP_NAME",
        format!(
            "App name {query:?} matched {} installed apps; specify a more exact name or bundle ID.",
            matches.len()
        ),
        Some("Use the exact `bundle_id` from `candidates`.".into()),
        serde_json::json!({
            "query": query,
            "candidates": candidates,
        }),
    )
}

fn detect_clipboard_image_uti(path: &Path, bytes: &[u8]) -> CoreResult<&'static str> {
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        return Ok("public.png");
    }
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return Ok("public.jpeg");
    }
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("png") => Ok("public.png"),
        Some("jpg" | "jpeg") => Ok("public.jpeg"),
        _ => Err(CoreError::coded(
            "INVALID_PARAMS",
            format!(
                "Unsupported clipboard image format for {}; only PNG and JPEG are supported.",
                path.display()
            ),
        )),
    }
}

fn parse_ax_action_name(raw: &str) -> CoreResult<AxAction> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "activate" | "press" | "tap" | "default" => Ok(AxAction::Activate),
        "increment" | "inc" | "+" => Ok(AxAction::Increment),
        "decrement" | "dec" | "-" => Ok(AxAction::Decrement),
        "scroll" | "scroll_to_visible" | "scroll-to-visible" => Ok(AxAction::ScrollToVisible),
        "show_menu" | "show-menu" | "menu" | "context_menu" => Ok(AxAction::ShowMenu),
        "magic_tap" | "magic-tap" => Ok(AxAction::MagicTap),
        other => Err(CoreError::coded(
            "INVALID_PARAMS",
            format!(
                "Unsupported ax_action {other:?}; expected activate, increment, decrement, scroll_to_visible, show_menu, or magic_tap."
            ),
        )),
    }
}

#[cfg(test)]
mod button_hold_tests {
    use super::*;

    fn lock_screen_element(label: &str) -> AxElement {
        AxElement {
            id: label.to_string(),
            role: "AXButton".into(),
            label: Some(label.to_string()),
            value: None,
            identifier: None,
            hint: None,
            frame: None,
            traits: Vec::new(),
            enabled: true,
            selected: false,
            focused: false,
            parent: None,
            depth: 0,
            pid: 1,
            app_pid: None,
            on_screen: true,
            raw: None,
            key: None,
        }
    }

    #[tokio::test]
    async fn typing_and_tapping_are_refused_on_the_lock_screen_unless_allowed() {
        let tmp = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        // The flashlight/camera pair is what a real lock screen exposes.
        backend.ax_screen.lock().await.elements =
            vec![lock_screen_element("손전등"), lock_screen_element("카메라")];
        let client = Arc::new(
            PhoneClient::new(
                Arc::clone(&backend) as Arc<dyn PhoneBackend>,
                ControlPolicy::new(true, false),
            )
            .with_runtime_dir(tmp.path().to_path_buf()),
        );

        let refused = client
            .act(&PhoneAction {
                action: Some("tap".into()),
                x: Some(590.0),
                y: Some(1300.0),
                ..Default::default()
            })
            .await
            .expect_err("a tap on the lock screen must be refused");
        assert_eq!(refused.code(), "DEVICE_LOCKED");

        // The policy paces mutations, so give each action room.
        tokio::time::sleep(Duration::from_millis(90)).await;

        // Hardware buttons stay usable: pressing one is how you wake the phone.
        client
            .act(&PhoneAction {
                action: Some("press_button".into()),
                button: Some("lock".into()),
                ..Default::default()
            })
            .await
            .expect("hardware buttons are allowed while locked");

        tokio::time::sleep(Duration::from_millis(90)).await;

        // Deliberate input on the lock screen is possible, but only when asked for.
        client
            .act(&PhoneAction {
                action: Some("tap".into()),
                x: Some(590.0),
                y: Some(1300.0),
                allow_while_locked: true,
                ..Default::default()
            })
            .await
            .expect("allow_while_locked permits the tap");
    }

    #[test]
    fn the_side_button_gets_a_longer_default_than_home() {
        // iOS drops a short side-button press in both directions.
        assert_eq!(
            resolve_button_hold_ms(None, HardwareButton::Lock).unwrap(),
            HardwareButton::Lock.default_press_ms()
        );
        assert!(resolve_button_hold_ms(None, HardwareButton::Lock).unwrap() >= 300);
        assert_eq!(
            resolve_button_hold_ms(None, HardwareButton::Home).unwrap(),
            150
        );
    }

    #[test]
    fn an_explicit_hold_wins_and_is_bounded() {
        assert_eq!(
            resolve_button_hold_ms(Some(0.5), HardwareButton::Lock).unwrap(),
            500
        );
        // Absurd values are clamped instead of becoming a 10-minute HID hold.
        assert_eq!(
            resolve_button_hold_ms(Some(600.0), HardwareButton::Lock).unwrap(),
            5_000
        );
        assert!(resolve_button_hold_ms(Some(0.0), HardwareButton::Lock).is_err());
        assert!(resolve_button_hold_ms(Some(f64::NAN), HardwareButton::Lock).is_err());
    }

    #[tokio::test]
    async fn act_button_forwards_the_hold_to_the_device() {
        let tmp = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        let client = Arc::new(
            PhoneClient::new(
                Arc::clone(&backend) as Arc<dyn PhoneBackend>,
                ControlPolicy::new(true, false),
            )
            .with_runtime_dir(tmp.path().to_path_buf()),
        );

        client
            .act(&PhoneAction {
                action: Some("press_button".into()),
                button: Some("lock".into()),
                hold: Some(0.5),
                ..Default::default()
            })
            .await
            .expect("press_button succeeds");

        let actions = backend.actions.lock().await;
        let press = actions
            .iter()
            .find(|action| action.kind == "press_button")
            .expect("press_button recorded");
        assert_eq!(press.detail["hold_ms"], 500);
    }
}

#[cfg(test)]
mod paste_prompt_tests {
    use agent_iphone_protocol::{AxElement, AxRect};

    use super::*;

    fn allow_paste_button() -> AxElement {
        let mut el = AxElement {
            id: "allow".into(),
            role: "AXButton".into(),
            label: Some("붙여넣기 허용".into()),
            value: None,
            identifier: None,
            hint: None,
            frame: Some(AxRect {
                x: 100.0,
                y: 200.0,
                w: 200.0,
                h: 60.0,
            }),
            traits: Vec::new(),
            enabled: true,
            selected: false,
            focused: false,
            parent: None,
            depth: 2,
            pid: 1,
            app_pid: None,
            on_screen: true,
            raw: None,
            key: None,
        };
        el.on_screen = true;
        el
    }

    #[tokio::test]
    async fn typing_through_the_clipboard_answers_the_allow_paste_alert() {
        let tmp = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        backend.ax_screen.lock().await.elements = vec![allow_paste_button()];
        let client = Arc::new(
            PhoneClient::new(
                Arc::clone(&backend) as Arc<dyn PhoneBackend>,
                ControlPolicy::new(true, false),
            )
            .with_runtime_dir(tmp.path().to_path_buf()),
        );

        let response = client
            .act(&PhoneAction {
                action: Some("type_text".into()),
                text: Some("테스트".into()),
                ..Default::default()
            })
            .await
            .expect("type_text succeeds");

        let text = response.to_string();
        assert!(
            text.contains("\"paste_permission_allowed\":true"),
            "the alert was not answered: {text}"
        );

        // The alert is answered by tapping it, and nothing else in this flow taps.
        let actions = backend.actions.lock().await;
        let taps: Vec<_> = actions
            .iter()
            .filter(|action| action.kind == "tap")
            .collect();
        assert_eq!(taps.len(), 1, "expected exactly one tap, got {taps:?}");
    }
}

#[cfg(test)]
mod wait_ready_tests {
    use std::sync::atomic::Ordering;

    use agent_iphone_protocol::AxAppInfo;

    use super::*;

    #[tokio::test]
    async fn wait_ready_staged_zero_screenshots_and_gone_app_departure() {
        let tmp = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        *backend.locked.lock().await = Some(true);
        backend.ax_screen.lock().await.apps = vec![AxAppInfo {
            name: Some("케이비 페이".to_string()),
            pid: 812,
            bundle_id: None,
        }];

        let client = Arc::new(
            PhoneClient::new(
                Arc::clone(&backend) as Arc<dyn PhoneBackend>,
                ControlPolicy::new(true, false),
            )
            .with_runtime_dir(tmp.path().to_path_buf()),
        );

        client
            .control_lock(
                "acquire",
                Some("sess-a"),
                Some("logfire-refund"),
                Some("KB Pay"),
                Some(60),
                false,
            )
            .await
            .unwrap();

        let client_b = Arc::clone(&client);
        let task_b = tokio::spawn(async move {
            client_b
                .wait_ready(&WaitReadyOptions {
                    timeout: Some(5.0),
                    interval: Some(0.05),
                    wait_lock: true,
                    wait_unlocked: true,
                    wait_unpaused: true,
                    gone_app: Some("케이비 페이".into()),
                    auto_acquire: true,
                    owner: Some("settings-worker".into()),
                    reason: Some("Configure Wi-Fi".into()),
                    ttl: Some(120),
                    session_key: Some("sess-b".into()),
                    ..Default::default()
                })
                .await
                .unwrap()
        });

        tokio::time::sleep(Duration::from_millis(80)).await;
        // Must NOT touch device status while Session A holds the lock!
        assert_eq!(backend.status_count.load(Ordering::Relaxed), 0);

        // 1. Session A releases -> still locked + explicit gone_app foreground
        client
            .control_lock("release", Some("sess-a"), None, None, None, false)
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(!task_b.is_finished());
        assert!(backend.status_count.load(Ordering::Relaxed) > 0);

        // 2. Human unlocks -> still blocked by explicit gone_app "케이비 페이"
        *backend.locked.lock().await = Some(false);
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(!task_b.is_finished());

        // 3. Pause + leave KB Pay -> still blocked by pause
        client.pause(Some("human".into())).await.unwrap();
        backend.ax_screen.lock().await.apps = vec![AxAppInfo {
            name: Some("Settings".to_string()),
            pid: 101,
            bundle_id: Some("com.apple.Preferences".to_string()),
        }];
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(!task_b.is_finished());

        // 4. Resume -> completes and atomically acquires lock with ZERO screenshots!
        client.resume().await.unwrap();
        let res = tokio::time::timeout(Duration::from_secs(2), task_b)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(res["ok"], true);
        assert_eq!(res["ready"], true);
        assert_eq!(res["acquired"], true);
        assert_eq!(res["control_lock"]["owner"], "settings-worker");
        assert_eq!(res["keep_awake_active"], true);
        assert_eq!(backend.screenshot_count.load(Ordering::Relaxed), 0);

        client
            .control_lock("release", Some("sess-b"), None, None, None, true)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn wait_ready_resolves_pid_bundle_id_and_times_out_cleanly() {
        let tmp = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        backend.ax_screen.lock().await.apps = vec![AxAppInfo {
            name: Some("Custom Finance".to_string()),
            pid: 909,
            bundle_id: None,
        }];
        backend
            .process_bundle_ids
            .lock()
            .await
            .insert(909, "com.kbcard.cxh.appcard".to_string());

        let client = PhoneClient::new(
            Arc::clone(&backend) as Arc<dyn PhoneBackend>,
            ControlPolicy::new(true, false),
        )
        .with_runtime_dir(tmp.path().to_path_buf());

        let res = client
            .wait_ready(&WaitReadyOptions {
                timeout: Some(0.18),
                interval: Some(0.05),
                wait_lock: false,
                wait_unlocked: false,
                wait_unpaused: false,
                gone_bundle_id: Some("com.kbcard".into()),
                ..Default::default()
            })
            .await
            .unwrap();

        assert_eq!(res["ok"], false);
        assert_eq!(res["timed_out"], true);
        assert_eq!(res["error"], "WAIT_READY_TIMEOUT");
        assert_eq!(
            res["matched_gone_app"]["bundle_id"],
            "com.kbcard.cxh.appcard"
        );
        assert_eq!(res["matched_gone_app"]["matched_bundle_id"], "com.kbcard");
        assert_eq!(backend.screenshot_count.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn status_device_block_and_rpc_record_syslog_dispatch() {
        let tmp = tempfile::tempdir().unwrap();
        let client = PhoneClient::mock(true, false).with_runtime_dir(tmp.path().to_path_buf());

        let st = client
            .dispatch("status", serde_json::json!({}))
            .await
            .unwrap();
        assert_eq!(st["ok"], true);
        assert_eq!(st["device"]["tunnel_mode"], "mock");
        assert!(st["device"]["udid"].as_str().is_some());

        let rec = client
            .dispatch("record", serde_json::json!({ "action": "status" }))
            .await
            .unwrap();
        assert_eq!(rec["ok"], true);

        let sys = client
            .dispatch("syslog", serde_json::json!({ "action": "status" }))
            .await
            .unwrap();
        assert_eq!(sys["ok"], true);

        // A fresh process has no capture. Reporting that as a healthy empty
        // read is what made `syslog start` followed by `syslog read` look like
        // a silent device.
        let read = client
            .dispatch("syslog", serde_json::json!({ "action": "read" }))
            .await
            .unwrap();
        assert_eq!(read["ok"], true);
        assert_eq!(read["count"], 0);
        assert_eq!(read["running"], false);
        assert!(read["hint"].as_str().unwrap_or("").contains("daemon start"));
    }

    fn make_ax_element(
        id: &str,
        role: &str,
        label: Option<&str>,
        value: Option<&str>,
        frame: agent_iphone_protocol::AxRect,
        focused: bool,
        selected: bool,
    ) -> AxElement {
        AxElement {
            id: id.into(),
            role: role.into(),
            label: label.map(ToString::to_string),
            value: value.map(ToString::to_string),
            identifier: None,
            hint: None,
            frame: Some(frame),
            traits: if focused {
                vec!["editing".into()]
            } else {
                vec![]
            },
            enabled: true,
            selected,
            focused,
            parent: None,
            depth: 1,
            pid: 1001,
            app_pid: None,
            on_screen: true,
            raw: None,
            key: None,
        }
    }

    #[tokio::test]
    async fn tap_and_batch_use_reliable_default_hold_and_respect_override() {
        let tmp = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = PhoneClient::new(Arc::clone(&backend) as Arc<dyn PhoneBackend>, policy)
            .with_runtime_dir(tmp.path().to_path_buf());

        // Default tap uses DEFAULT_TAP_HOLD_SECS (0.1s)
        let res = client
            .act(&PhoneAction {
                action: Some("tap".into()),
                x: Some(0.5),
                y: Some(0.5),
                coord_space: Some("normalized".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(res["ok"], true);
        assert!((res["hold"].as_f64().unwrap() - DEFAULT_TAP_HOLD_SECS).abs() < 1e-6);

        // Explicit hold override is honored
        let res_override = client
            .act(&PhoneAction {
                action: Some("tap".into()),
                x: Some(0.5),
                y: Some(0.5),
                coord_space: Some("normalized".into()),
                hold: Some(0.18),
                ..Default::default()
            })
            .await
            .unwrap();
        assert!((res_override["hold"].as_f64().unwrap() - 0.18).abs() < 1e-6);

        // Invalid negative hold is rejected
        let bad = client
            .act(&PhoneAction {
                action: Some("tap".into()),
                x: Some(0.5),
                y: Some(0.5),
                coord_space: Some("normalized".into()),
                hold: Some(-0.1),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(bad.code(), "INVALID_PARAMS");

        // Batch tap steps also inherit default hold and support explicit hold override
        let batch_res = client
            .batch(
                &[
                    serde_json::json!({ "action": "tap", "x": 0.4, "y": 0.4, "coord_space": "normalized" }),
                    serde_json::json!({ "action": "tap", "x": 0.6, "y": 0.6, "coord_space": "normalized", "hold": 0.15 }),
                ],
                None,
                true,
                false,
                None,
                false,
                false,
                false,
                None,
            )
            .await
            .unwrap();
        assert_eq!(batch_res["ok"], true);

        let recorded = backend.actions.lock().await;
        let holds: Vec<f64> = recorded
            .iter()
            .filter(|a| a.kind == "tap")
            .map(|a| a.detail["hold"].as_f64().unwrap())
            .collect();
        assert_eq!(holds, vec![0.1, 0.18, 0.1, 0.15]);
    }

    #[test]
    fn post_fill_value_handles_relocated_search_bar_and_label_shift() {
        let pre = FillTargetMeta {
            identifier: None,
            role: Some("search_field".into()),
            label: Some("검색".into()),
            is_secure: false,
            value_before: Some("".into()),
        };
        // Simulates iOS 27 Settings search bar moving from y=786 -> y=479 above keyboard,
        // changing role to text_field and dropping placeholder label when filled with Korean+ASCII.
        let after_scr = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: vec![AxAppInfo {
                name: Some("Settings".into()),
                pid: 1001,
                bundle_id: Some("com.apple.Preferences".into()),
            }],
            elements: vec![make_ax_element(
                "sf001",
                "text_field",
                None,
                Some("와이파이 Wi-Fi 27"),
                agent_iphone_protocol::AxRect {
                    x: 16.0,
                    y: 479.0,
                    w: 361.0,
                    h: 40.0,
                },
                true,
                false,
            )],
            element_count: 1,
        };
        let sel = parse_selector("검색").unwrap();
        let val = resolve_post_fill_value(&after_scr, &pre, Some(&sel), "와이파이 Wi-Fi 27");
        assert_eq!(val.as_deref(), Some("와이파이 Wi-Fi 27"));

        // Paste-denied scenario: focused field stays empty -> returns Some("") so evaluator flags ValueUnchanged
        let empty_after = AxScreen {
            elements: vec![make_ax_element(
                "sf001",
                "search_field",
                Some("검색"),
                Some(""),
                agent_iphone_protocol::AxRect {
                    x: 16.0,
                    y: 479.0,
                    w: 361.0,
                    h: 40.0,
                },
                true,
                false,
            )],
            ..after_scr.clone()
        };
        let empty_val =
            resolve_post_fill_value(&empty_after, &pre, Some(&sel), "와이파이 Wi-Fi 27");
        assert_eq!(empty_val.as_deref(), Some(""));
        let (changed, warn) =
            evaluate_value_change(Some(""), empty_val.as_deref(), "와이파이 Wi-Fi 27", false);
        assert_eq!(changed, Some(false));
        assert_eq!(warn.unwrap().code, InputWarningCode::ValueUnchanged);
    }

    #[tokio::test]
    async fn scroll_uses_viewport_direction_while_swipe_keeps_finger_direction() {
        let tmp = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = PhoneClient::new(Arc::clone(&backend) as Arc<dyn PhoneBackend>, policy)
            .with_runtime_dir(tmp.path().to_path_buf());

        // `scroll(direction="down")` must drag finger UPWARD (y1 > y2) to reveal content below.
        client
            .act(&PhoneAction {
                action: Some("scroll".into()),
                direction: Some("down".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        // `scroll(direction="up")` must drag finger DOWNWARD (y1 < y2).
        client
            .act(&PhoneAction {
                action: Some("scroll".into()),
                direction: Some("up".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        // `scroll(direction="right")` must drag finger LEFT (x1 > x2).
        client
            .act(&PhoneAction {
                action: Some("scroll".into()),
                direction: Some("right".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        // `swipe(direction="down")` keeps finger-down semantics (y1 < y2).
        client
            .act(&PhoneAction {
                action: Some("swipe".into()),
                direction: Some("down".into()),
                ..Default::default()
            })
            .await
            .unwrap();

        let actions = backend.actions.lock().await;
        let drags: Vec<_> = actions.iter().filter(|a| a.kind == "drag").collect();
        assert_eq!(drags.len(), 4);
        assert!(drags[0].detail["y1"].as_u64().unwrap() > drags[0].detail["y2"].as_u64().unwrap());
        assert!(drags[1].detail["y1"].as_u64().unwrap() < drags[1].detail["y2"].as_u64().unwrap());
        assert!(drags[2].detail["x1"].as_u64().unwrap() > drags[2].detail["x2"].as_u64().unwrap());
        assert!(drags[3].detail["y1"].as_u64().unwrap() < drags[3].detail["y2"].as_u64().unwrap());
    }

    #[test]
    fn bottom_chrome_obstruction_protects_adjacent_rows_without_affecting_chrome_itself() {
        let search_bar = make_ax_element(
            "search01",
            "search_field",
            Some("검색"),
            None,
            agent_iphone_protocol::AxRect {
                x: 16.0,
                y: 786.0,
                w: 361.0,
                h: 44.0,
            },
            false,
            false,
        );
        let adjacent_row = make_ax_element(
            "row_near",
            "button",
            Some("개인정보 보호 및 보안"),
            None,
            agent_iphone_protocol::AxRect {
                x: 16.0,
                y: 736.0,
                w: 361.0,
                h: 44.0,
            },
            false,
            false,
        );
        let safe_row = make_ax_element(
            "row_safe",
            "button",
            Some("일반"),
            None,
            agent_iphone_protocol::AxRect {
                x: 16.0,
                y: 260.0,
                w: 361.0,
                h: 44.0,
            },
            false,
            false,
        );
        let screen = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: vec![],
            elements: vec![safe_row.clone(), adjacent_row.clone(), search_bar.clone()],
            element_count: 3,
        };

        let obs = detect_bottom_chrome_obstruction(&adjacent_row, &screen)
            .expect("row at y=736..780 adjacent to search bar at y=786 must trigger auto-scroll");
        assert!(obs.scroll_from_y > obs.scroll_to_y);
        assert!(detect_bottom_chrome_obstruction(&safe_row, &screen).is_none());
        assert!(detect_bottom_chrome_obstruction(&search_bar, &screen).is_none());
    }

    #[tokio::test]
    async fn ax_press_accepts_selector_and_detects_silent_no_op_on_stateful_backend() {
        struct StatefulTestBackend {
            inner: MockPhoneBackend,
            change_on_tap: std::sync::atomic::AtomicBool,
            tap_holds: Arc<Mutex<Vec<f64>>>,
        }

        #[async_trait::async_trait]
        impl PhoneBackend for StatefulTestBackend {
            fn platform(&self) -> &'static str {
                "ios"
            }
            fn is_mock(&self) -> bool {
                false
            }
            async fn list_devices(&self) -> CoreResult<Vec<DiscoveredDevice>> {
                self.inner.list_devices().await
            }
            async fn status(&self) -> CoreResult<agent_iphone_protocol::PhysicalDeviceInfo> {
                self.inner.status().await
            }
            async fn screenshot(&self, jpeg: bool) -> CoreResult<Vec<u8>> {
                self.inner.screenshot(jpeg).await
            }
            async fn list_apps(
                &self,
                h: bool,
                i: bool,
                q: Option<&str>,
            ) -> CoreResult<Vec<AppInfoEntry>> {
                self.inner.list_apps(h, i, q).await
            }
            async fn launch_app(
                &self,
                b: &str,
                a: &[String],
                k: bool,
                e: Option<&HashMap<String, String>>,
            ) -> CoreResult<u32> {
                self.inner.launch_app(b, a, k, e).await
            }
            async fn terminate_app(&self, b: &str) -> CoreResult<Vec<u32>> {
                self.inner.terminate_app(b).await
            }
            async fn icons(&self) -> CoreResult<Vec<IconEntry>> {
                self.inner.icons().await
            }
            async fn rotate(&self, d: &str) -> CoreResult<String> {
                self.inner.rotate(d).await
            }
            async fn tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
                self.tap_with_hold(hx, hy, DEFAULT_TAP_HOLD_SECS).await
            }
            async fn tap_with_hold(&self, hx: u16, hy: u16, hold_secs: f64) -> CoreResult<()> {
                self.tap_holds.lock().await.push(hold_secs);
                if self.change_on_tap.load(Ordering::SeqCst) {
                    let mut scr = self.inner.ax_screen.lock().await;
                    for el in &mut scr.elements {
                        if el.label.as_deref() == Some("스톱워치") {
                            el.selected = true;
                        }
                    }
                }
                self.inner.tap_with_hold(hx, hy, hold_secs).await
            }
            async fn double_tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
                self.inner.double_tap(hx, hy).await
            }
            async fn long_press(&self, hx: u16, hy: u16, h: f64) -> CoreResult<()> {
                self.inner.long_press(hx, hy, h).await
            }
            async fn drag(
                &self,
                x1: u16,
                y1: u16,
                x2: u16,
                y2: u16,
                d: f64,
                s: usize,
            ) -> CoreResult<()> {
                self.inner.drag(x1, y1, x2, y2, d, s).await
            }
            async fn pinch(
                &self,
                cx: u16,
                cy: u16,
                sc: f64,
                r: f64,
                d: f64,
                s: usize,
            ) -> CoreResult<()> {
                self.inner.pinch(cx, cy, sc, r, d, s).await
            }
            async fn type_text(&self, t: &str, m: &str, c: bool, s: bool) -> CoreResult<String> {
                self.inner.type_text(t, m, c, s).await
            }
            async fn press_key(&self, k: &str, c: usize) -> CoreResult<()> {
                self.inner.press_key(k, c).await
            }
            async fn press_button(&self, b: HardwareButton, h: u64) -> CoreResult<()> {
                self.inner.press_button(b, h).await
            }
            async fn keep_awake_pulse(&self) -> CoreResult<()> {
                self.inner.keep_awake_pulse().await
            }
            async fn sleep_hid_and_display(&self) -> CoreResult<()> {
                self.inner.sleep_hid_and_display().await
            }
            async fn display_status(&self) -> CoreResult<Value> {
                self.inner.display_status().await
            }
            async fn read_ax(
                &self,
                m: Option<Duration>,
                f: bool,
                o: bool,
                r: bool,
            ) -> CoreResult<(u64, AxScreen)> {
                self.inner.read_ax(m, f, o, r).await
            }
            async fn push_file(
                &self,
                l: &Path,
                r: &str,
                d: FileDomain,
                i: Option<&str>,
                t: FileTransport,
            ) -> CoreResult<u64> {
                self.inner.push_file(l, r, d, i, t).await
            }
            async fn pull_file(
                &self,
                r: &str,
                l: &Path,
                o: bool,
                d: FileDomain,
                i: Option<&str>,
                t: FileTransport,
            ) -> CoreResult<u64> {
                self.inner.pull_file(r, l, o, d, i, t).await
            }
            async fn syslog_start(
                &self,
                p: Option<u32>,
            ) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.inner.syslog_start(p).await
            }
            async fn syslog_read(
                &self,
                f: &SyslogFilter,
            ) -> CoreResult<Vec<agent_iphone_protocol::SyslogEntry>> {
                self.inner.syslog_read(f).await
            }
            async fn syslog_stop(&self) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.inner.syslog_stop().await
            }
            async fn syslog_status(&self) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.inner.syslog_status().await
            }
            async fn record_start(
                &self,
                o: PathBuf,
                d: i64,
                r: u16,
                m: Option<f64>,
            ) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.inner.record_start(o, d, r, m).await
            }
            async fn record_stop(&self) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.inner.record_stop().await
            }
            async fn record_status(&self) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.inner.record_status().await
            }
        }

        let tmp = tempfile::tempdir().unwrap();
        let inner = MockPhoneBackend::default();
        inner.ax_screen.lock().await.elements.push(make_ax_element(
            "tab_sw",
            "tab",
            Some("스톱워치"),
            None,
            agent_iphone_protocol::AxRect {
                x: 200.0,
                y: 800.0,
                w: 80.0,
                h: 44.0,
            },
            false,
            false,
        ));
        let backend = Arc::new(StatefulTestBackend {
            inner,
            change_on_tap: std::sync::atomic::AtomicBool::new(false),
            tap_holds: Arc::new(Mutex::new(Vec::new())),
        });
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = PhoneClient::new(Arc::clone(&backend) as Arc<dyn PhoneBackend>, policy)
            .with_runtime_dir(tmp.path().to_path_buf());

        // 1. Silent no-op: accepts `selector` param, retries with 0.14s dwell, reports ok:false
        let noop = client
            .act(&PhoneAction {
                action: Some("ax_press".into()),
                selector: Some(Value::String("스톱워치".into())),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(noop["ok"], false);
        assert_eq!(noop["error"], "AX_PRESS_NO_EFFECT");
        assert_eq!(noop["verified"], false);
        assert_eq!(noop["screen_changed"], false);
        assert_eq!(backend.tap_holds.lock().await.as_slice(), &[0.1, 0.14]);

        // 2. When tap mutates AX state, `ax_press` with selector object succeeds & verifies
        backend.change_on_tap.store(true, Ordering::SeqCst);
        let ok_res = client
            .act(&PhoneAction {
                action: Some("ax_press".into()),
                selector: Some(serde_json::json!({ "label": "스톱워치", "role": "tab" })),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(ok_res["ok"], true);
        assert_eq!(ok_res["verified"], true);
        assert_eq!(ok_res["screen_changed"], true);
    }

    #[tokio::test]
    async fn doctor_device_returns_ok_false_when_device_connection_fails() {
        struct FailingDeviceBackend(MockPhoneBackend);

        #[async_trait::async_trait]
        impl PhoneBackend for FailingDeviceBackend {
            fn platform(&self) -> &'static str {
                "ios"
            }
            async fn list_devices(&self) -> CoreResult<Vec<DiscoveredDevice>> {
                Ok(vec![])
            }
            async fn status(&self) -> CoreResult<agent_iphone_protocol::PhysicalDeviceInfo> {
                Err(CoreError::coded("PROTOCOL_ERROR", "device unreachable"))
            }
            async fn screenshot(&self, j: bool) -> CoreResult<Vec<u8>> {
                self.0.screenshot(j).await
            }
            async fn list_apps(
                &self,
                h: bool,
                i: bool,
                q: Option<&str>,
            ) -> CoreResult<Vec<AppInfoEntry>> {
                self.0.list_apps(h, i, q).await
            }
            async fn launch_app(
                &self,
                b: &str,
                a: &[String],
                k: bool,
                e: Option<&HashMap<String, String>>,
            ) -> CoreResult<u32> {
                self.0.launch_app(b, a, k, e).await
            }
            async fn terminate_app(&self, b: &str) -> CoreResult<Vec<u32>> {
                self.0.terminate_app(b).await
            }
            async fn icons(&self) -> CoreResult<Vec<IconEntry>> {
                self.0.icons().await
            }
            async fn rotate(&self, d: &str) -> CoreResult<String> {
                self.0.rotate(d).await
            }
            async fn tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
                self.0.tap(hx, hy).await
            }
            async fn double_tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
                self.0.double_tap(hx, hy).await
            }
            async fn long_press(&self, hx: u16, hy: u16, h: f64) -> CoreResult<()> {
                self.0.long_press(hx, hy, h).await
            }
            async fn drag(
                &self,
                x1: u16,
                y1: u16,
                x2: u16,
                y2: u16,
                d: f64,
                s: usize,
            ) -> CoreResult<()> {
                self.0.drag(x1, y1, x2, y2, d, s).await
            }
            async fn pinch(
                &self,
                cx: u16,
                cy: u16,
                sc: f64,
                r: f64,
                d: f64,
                s: usize,
            ) -> CoreResult<()> {
                self.0.pinch(cx, cy, sc, r, d, s).await
            }
            async fn type_text(&self, t: &str, m: &str, c: bool, s: bool) -> CoreResult<String> {
                self.0.type_text(t, m, c, s).await
            }
            async fn press_key(&self, k: &str, c: usize) -> CoreResult<()> {
                self.0.press_key(k, c).await
            }
            async fn press_button(&self, b: HardwareButton, h: u64) -> CoreResult<()> {
                self.0.press_button(b, h).await
            }
            async fn keep_awake_pulse(&self) -> CoreResult<()> {
                self.0.keep_awake_pulse().await
            }
            async fn sleep_hid_and_display(&self) -> CoreResult<()> {
                self.0.sleep_hid_and_display().await
            }
            async fn display_status(&self) -> CoreResult<Value> {
                self.0.display_status().await
            }
            async fn read_ax(
                &self,
                _: Option<Duration>,
                _: bool,
                _: bool,
                _: bool,
            ) -> CoreResult<(u64, AxScreen)> {
                Err(CoreError::coded("PROTOCOL_ERROR", "ax unavailable"))
            }
            async fn push_file(
                &self,
                l: &Path,
                r: &str,
                d: FileDomain,
                i: Option<&str>,
                t: FileTransport,
            ) -> CoreResult<u64> {
                self.0.push_file(l, r, d, i, t).await
            }
            async fn pull_file(
                &self,
                r: &str,
                l: &Path,
                o: bool,
                d: FileDomain,
                i: Option<&str>,
                t: FileTransport,
            ) -> CoreResult<u64> {
                self.0.pull_file(r, l, o, d, i, t).await
            }
            async fn syslog_start(
                &self,
                p: Option<u32>,
            ) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.0.syslog_start(p).await
            }
            async fn syslog_read(
                &self,
                f: &SyslogFilter,
            ) -> CoreResult<Vec<agent_iphone_protocol::SyslogEntry>> {
                self.0.syslog_read(f).await
            }
            async fn syslog_stop(&self) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.0.syslog_stop().await
            }
            async fn syslog_status(&self) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.0.syslog_status().await
            }
            async fn record_start(
                &self,
                o: PathBuf,
                d: i64,
                r: u16,
                m: Option<f64>,
            ) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.0.record_start(o, d, r, m).await
            }
            async fn record_stop(&self) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.0.record_stop().await
            }
            async fn record_status(&self) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.0.record_status().await
            }
        }

        let tmp = tempfile::tempdir().unwrap();
        let client = PhoneClient::new(
            Arc::new(FailingDeviceBackend(MockPhoneBackend::default())),
            ControlPolicy::new(false, false),
        )
        .with_runtime_dir(tmp.path().to_path_buf());

        // Local-only doctor succeeds
        let local = client.doctor(false, false).await.unwrap();
        assert_eq!(local["ok"], true);
        assert!(local["checks"]["ocr"]["active_engine"].is_string());
        assert!(local["checks"]["pairings"]["primary_pairing_dir"].is_string());

        // `--device` doctor returns ok: false + failed_checks while preserving full diagnostic JSON
        let dev = client.doctor(false, true).await.unwrap();
        assert_eq!(dev["ok"], false);
        assert_eq!(
            dev["checks"]["device_status_error"]["error"],
            "PROTOCOL_ERROR"
        );
        assert_eq!(dev["checks"]["remote_ax"]["error"], "PROTOCOL_ERROR");
        let failed: Vec<&str> = dev["failed_checks"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert!(failed.contains(&"device_status"));
        assert!(failed.contains(&"remote_ax"));
    }

    #[tokio::test]
    async fn observe_warns_when_output_dir_component_is_stripped() {
        let tmp = tempfile::tempdir().unwrap();
        let client = PhoneClient::mock(false, false).with_runtime_dir(tmp.path().to_path_buf());

        // Bare filename -> no stripping warning
        let bare = client
            .observe(&ObserveOptions {
                output_path: Some("shot.png".into()),
                elements_mode: Some("none".into()),
                include_image: false,
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(bare.warnings.is_empty());
        assert!(bare.screenshot_path.ends_with("shot.png"));

        // Path with directory component -> stripped with clear warning
        let stripped = client
            .observe(&ObserveOptions {
                output_path: Some("/tmp/outside/custom.png".into()),
                elements_mode: Some("none".into()),
                include_image: false,
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(stripped.screenshot_path.ends_with("custom.png"));
        assert!(
            stripped
                .warnings
                .iter()
                .any(|w| w.contains("stripped") && w.contains("runtime screenshots directory"))
        );

        // Windows-style path separator is also stripped cleanly on any OS
        let win_stripped = client
            .observe(&ObserveOptions {
                output_path: Some(r"C:\Users\me\Desktop\win.png".into()),
                elements_mode: Some("none".into()),
                include_image: false,
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(win_stripped.screenshot_path.ends_with("win.png"));
        assert!(win_stripped.warnings.iter().any(|w| w.contains("stripped")));

        // Windows drive-relative path (`C:escape.png`) is also confined inside runtime_dir
        let drive_rel = client
            .observe(&ObserveOptions {
                output_path: Some("C:escape.png".into()),
                elements_mode: Some("none".into()),
                include_image: false,
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(drive_rel.screenshot_path.ends_with("escape.png"));
        assert!(Path::new(&drive_rel.screenshot_path).starts_with(tmp.path()));
        assert!(drive_rel.warnings.iter().any(|w| w.contains("stripped")));
    }

    #[tokio::test]
    async fn batch_flow_steps_read_list_assert_when_and_refs() {
        let tmp = tempfile::tempdir().unwrap();
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = PhoneClient::new(Arc::new(MockPhoneBackend::default()), policy)
            .with_runtime_dir(tmp.path().to_path_buf());

        // read_list hands out AX refs, `store` exposes them as template vars, and a
        // later tap resolves `@eN` against that snapshot instead of an observation.
        let flow = client
            .batch_with_options(
                &[
                    serde_json::json!({ "action": "read_list", "store": "rows" }),
                    serde_json::json!({ "action": "tap", "ref": "@e3" }),
                    serde_json::json!({ "action": "assert", "text": "{{rows.elements.2.value}}" }),
                ],
                None,
                &BatchOptions {
                    stop_on_error: true,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(flow["ok"], true, "{flow}");
        let read = &flow["results"][0]["result"];
        assert_eq!(read["element_count"], 3);
        assert_eq!(read["elements"][2]["ref"], "@e3");
        assert_eq!(read["stored_as"], "rows");
        assert!(
            read.get("ref_map").is_none(),
            "ref_map is internal plumbing, not output"
        );
        assert_eq!(flow["results"][1]["result"]["ok"], true);
        assert_eq!(flow["results"][2]["result"]["matched"], true);

        // A failed assert stops the flow and names itself.
        let failed = client
            .batch_with_options(
                &[
                    serde_json::json!({ "action": "assert", "label": "Nonexistent", "timeout": 0.05 }),
                    serde_json::json!({ "action": "home" }),
                ],
                None,
                &BatchOptions {
                    stop_on_error: true,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(failed["ok"], false);
        assert_eq!(failed["steps_executed"], 1);
        assert_eq!(failed["results"][0]["error"]["error"], "ASSERT_FAILED");

        // `when` runs only the matching branch.
        let when = client
            .batch_with_options(
                &[serde_json::json!({
                    "action": "when",
                    "condition": { "label": "Wi-Fi" },
                    "then": [{ "action": "read_list", "store": "inner" }, { "action": "home" }],
                    "else": [{ "action": "home" }]
                })],
                None,
                &BatchOptions::default(),
            )
            .await
            .unwrap();
        let node = &when["results"][0]["result"];
        assert_eq!(node["matched"], true);
        assert_eq!(node["branch"], "then");
        assert_eq!(node["steps_executed"], 2);
        assert_eq!(node["ok"], true);

        let else_branch = client
            .batch_with_options(
                &[serde_json::json!({
                    "action": "when",
                    "label": "Nonexistent",
                    "then": [{ "action": "home" }],
                    "else": []
                })],
                None,
                &BatchOptions::default(),
            )
            .await
            .unwrap();
        assert_eq!(else_branch["results"][0]["result"]["matched"], false);
        assert_eq!(else_branch["results"][0]["result"]["branch"], "else");

        // An unusable condition object is rejected instead of silently passing.
        let bad = client
            .batch_with_options(
                &[serde_json::json!({ "action": "assert" })],
                None,
                &BatchOptions::default(),
            )
            .await
            .unwrap();
        assert_eq!(bad["results"][0]["error"]["error"], "INVALID_PARAMS");

        // Nesting is capped so a runaway branch cannot hang the device session.
        let mut step = serde_json::json!({ "action": "home" });
        for _ in 0..=FLOW_MAX_DEPTH {
            step = serde_json::json!({ "action": "when", "label": "Wi-Fi", "then": [step] });
        }
        let deep = client
            .batch_with_options(&[step], None, &BatchOptions::default())
            .await
            .unwrap();
        assert_eq!(deep["ok"], false, "{deep}");
        assert!(
            deep.to_string().contains("FLOW_DEPTH_EXCEEDED"),
            "deep flow must report the cap: {deep}"
        );
    }

    #[tokio::test]
    async fn core_sota_journal_taint_secrets_estop_epoch_resume_token_and_batch_elements() {
        use crate::secrets::{FillSecretRequest, InMemorySecretProvider, SecretHandle};

        let tmp = tempfile::tempdir().unwrap();
        let mem_secrets = Arc::new(InMemorySecretProvider::new());
        mem_secrets.insert("otp_pin", b"246810".to_vec());

        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = PhoneClient::new(Arc::new(MockPhoneBackend::default()), policy)
            .with_runtime_dir(tmp.path().to_path_buf())
            .with_secret_provider(mem_secrets);

        // 1. ExecutionJournal + TaintTracker flow
        client
            .taint_tracker()
            .mark_tainted("simulated drop", Some(1));
        assert_eq!(
            client
                .act(&PhoneAction {
                    action: Some("home".into()),
                    ..Default::default()
                })
                .await
                .unwrap_err()
                .code(),
            "SESSION_TAINTED"
        );
        assert_eq!(
            client.clear_taint(false).unwrap_err().code(),
            "TAINT_REQUIRES_OBSERVE"
        );

        // Fresh observe unlocks clear_taint
        let _obs = client
            .observe(&ObserveOptions {
                include_image: false,
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(!client.clear_taint(false).unwrap().tainted);
        assert!(
            client
                .act(&PhoneAction {
                    action: Some("home".into()),
                    request_id: Some("idem-1".into()),
                    ..Default::default()
                })
                .await
                .is_ok()
        );
        assert!(client.journal().last().unwrap().effect.is_done());

        // 2. Zero-touch fill_secret
        let secret_res = client
            .fill_secret(&FillSecretRequest {
                handle: SecretHandle::new("memory", "otp_pin"),
                clear: false,
                submit: false,
                type_method: None,
                session_key: None,
                approval_card_id: None,
                require_human_approval: false,
            })
            .await
            .unwrap();
        assert_eq!(secret_res["ok"], true);
        assert!(!secret_res.to_string().contains("246810"));

        // 3. Per-device estop + monotonic control_epoch fencing
        let epoch_before = client.control_epoch().unwrap();
        let estop = client.trigger_estop("safety halt").unwrap();
        assert!(estop.active);
        assert!(estop.control_epoch > epoch_before);
        assert_eq!(
            client.check_control_epoch(epoch_before).unwrap_err().code(),
            "STALE_CONTROL_EPOCH"
        );
        assert_eq!(
            client
                .act(&PhoneAction {
                    action: Some("home".into()),
                    ..Default::default()
                })
                .await
                .unwrap_err()
                .code(),
            "DEVICE_ESTOPPED"
        );
        client.clear_estop().unwrap();

        // 4. One-time ResumeToken
        client.policy().set_paused(true, Some("auth".into()));
        let tok = client.issue_resume_token("dev-1", "FaceID", 60);
        let resumed = client.resume_with_token(&tok.token, "dev-1").await.unwrap();
        assert_eq!(resumed["paused"], false);
        assert_eq!(
            client
                .resume_with_token(&tok.token, "dev-1")
                .await
                .unwrap_err()
                .code(),
            "RESUME_TOKEN_ALREADY_USED"
        );

        // 5. After handback, fresh observe is required before batch/act mutations
        client.observe(&ObserveOptions::default()).await.unwrap();

        // 6. Batch `list_elements_at_end`
        let batch_res = client
            .batch_with_options(
                &[serde_json::json!({ "action": "home" })],
                None,
                &BatchOptions {
                    list_elements_at_end: true,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(batch_res["ok"], true);
        assert!(batch_res["elements_at_end"].is_array());
    }

    #[test]
    fn ax_vision_fusion_enriches_icon_labels_and_preserves_unmatched() {
        use agent_iphone_protocol::{AxElement, AxRect, AxScreen};
        use agent_iphone_vision::{Bounds, Point2i};

        let ax = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: vec![],
            elements: vec![
                // 44x44pt Search button at top-right (3x pixel: x=1017..1149, y=180..312)
                AxElement {
                    id: "ax_search".into(),
                    role: "button".into(),
                    label: Some("검색".into()),
                    value: None,
                    identifier: Some("searchButton".into()),
                    hint: None,
                    frame: Some(AxRect {
                        x: 339.0,
                        y: 60.0,
                        w: 44.0,
                        h: 44.0,
                    }),
                    traits: vec![],
                    enabled: true,
                    selected: false,
                    focused: false,
                    parent: None,
                    depth: 2,
                    pid: 100,
                    app_pid: None,
                    on_screen: true,
                    raw: None,
                    key: None,
                },
                // Full-screen background container should be ignored
                AxElement {
                    id: "ax_bg".into(),
                    role: "group".into(),
                    label: Some("Background".into()),
                    value: None,
                    identifier: None,
                    hint: None,
                    frame: Some(AxRect {
                        x: 0.0,
                        y: 0.0,
                        w: 393.0,
                        h: 852.0,
                    }),
                    traits: vec![],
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
                },
            ],
            element_count: 2,
        };

        let mut elements = vec![
            // Small icon centered inside the 44x44pt Search button hit target
            UiElement {
                ref_id: "@e1".into(),
                label: "ICON".into(),
                role: "button".into(),
                bounds: Bounds {
                    x: 1050,
                    y: 215,
                    width: 64,
                    height: 64,
                },
                center: Point2i { x: 1082, y: 247 },
                confidence: Some(88.0),
                source: "onnx-vision".into(),
                identifier: None,
                value: None,
                coord_source: Some("pixels".into()),
            },
            // Unmatched icon in canvas/WebView region stays "ICON"
            UiElement {
                ref_id: "@e2".into(),
                label: "ICON".into(),
                role: "button".into(),
                bounds: Bounds {
                    x: 100,
                    y: 1200,
                    width: 60,
                    height: 60,
                },
                center: Point2i { x: 130, y: 1230 },
                confidence: Some(75.0),
                source: "onnx-vision".into(),
                identifier: None,
                value: None,
                coord_source: Some("pixels".into()),
            },
        ];

        enrich_vision_elements_with_ax(&mut elements, &ax, 1179, 2556, None);

        assert_eq!(elements[0].label, "검색");
        assert_eq!(elements[0].source, "onnx-vision+ax");
        assert_eq!(elements[0].identifier.as_deref(), Some("searchButton"));
        assert_eq!(elements[1].label, "ICON");
        assert_eq!(elements[1].source, "onnx-vision");
    }

    fn make_test_ax_element(
        id: &str,
        role: &str,
        label: &str,
        rect: [f64; 4],
        traits: Vec<&str>,
    ) -> agent_iphone_protocol::AxElement {
        agent_iphone_protocol::AxElement {
            id: id.into(),
            role: role.into(),
            label: Some(label.into()),
            value: None,
            identifier: None,
            hint: None,
            frame: Some(agent_iphone_protocol::AxRect {
                x: rect[0],
                y: rect[1],
                w: rect[2],
                h: rect[3],
            }),
            traits: traits.into_iter().map(str::to_string).collect(),
            enabled: true,
            selected: false,
            focused: false,
            parent: None,
            depth: 2,
            pid: 100,
            app_pid: None,
            on_screen: true,
            raw: None,
            key: None,
        }
    }

    fn make_test_ui_element(ref_id: &str, label: &str, role: &str, bounds: [i32; 4]) -> UiElement {
        let [x, y, width, height] = bounds;
        UiElement {
            ref_id: ref_id.into(),
            label: label.into(),
            role: role.into(),
            bounds: agent_iphone_vision::Bounds {
                x,
                y,
                width,
                height,
            },
            center: agent_iphone_vision::Point2i {
                x: x + width / 2,
                y: y + height / 2,
            },
            confidence: Some(90.0),
            source: "onnx-vision".into(),
            identifier: None,
            value: None,
            coord_source: Some("pixels".into()),
        }
    }

    #[test]
    fn ax_vision_fusion_appends_interactive_button_inside_noninteractive_ocr_card() {
        use agent_iphone_protocol::AxScreen;

        // 1:1 coordinate mapping (393x852) for easy geometry verification
        let ax = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: vec![],
            elements: vec![make_test_ax_element(
                "ax_join",
                "button",
                "Join",
                [300.0, 220.0, 60.0, 36.0],
                vec![],
            )],
            element_count: 1,
        };

        // Wide non-interactive OCR text card spanning the whole row including the Join button
        let mut elements = vec![make_test_ui_element(
            "@e1",
            "Daily Standup at 10:00 AM",
            "text",
            [16, 200, 360, 80],
        )];

        enrich_vision_elements_with_ax(&mut elements, &ax, 393, 852, None);

        assert_eq!(elements.len(), 2);
        assert!(
            elements
                .iter()
                .any(|e| e.label == "Daily Standup at 10:00 AM")
        );
        let join = elements
            .iter()
            .find(|e| e.label == "Join")
            .expect("interactive AX button inside OCR card must be appended");
        assert_eq!(join.role, "button");
        assert_eq!(join.source, "ax");
    }

    #[test]
    fn ax_vision_fusion_demerges_ocr_box_spanning_two_interactive_ax_buttons() {
        use agent_iphone_protocol::AxScreen;

        let ax = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: vec![],
            elements: vec![
                make_test_ax_element(
                    "ax_cancel",
                    "button",
                    "Cancel",
                    [40.0, 400.0, 120.0, 44.0],
                    vec![],
                ),
                make_test_ax_element(
                    "ax_confirm",
                    "button",
                    "Confirm",
                    [220.0, 400.0, 120.0, 44.0],
                    vec![],
                ),
            ],
            element_count: 2,
        };

        // Single merged OCR box covering both Cancel and Confirm
        let mut elements = vec![make_test_ui_element(
            "@e1",
            "Cancel Confirm",
            "text",
            [36, 396, 310, 52],
        )];

        enrich_vision_elements_with_ax(&mut elements, &ax, 393, 852, None);

        assert_eq!(elements.len(), 2);
        assert_eq!(elements[0].ref_id, "@e1");
        assert_eq!(elements[0].label, "Cancel");
        assert_eq!(elements[0].role, "button");
        assert_eq!(elements[1].ref_id, "@e2");
        assert_eq!(elements[1].label, "Confirm");
        assert_eq!(elements[1].role, "button");
    }

    #[test]
    fn ax_vision_fusion_preserves_non_overlapping_icons_in_shared_container() {
        use agent_iphone_protocol::AxScreen;

        let ax = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: vec![],
            elements: vec![
                // Shared container wrapping two distinct non-overlapping icons
                make_test_ax_element(
                    "ax_bar",
                    "group",
                    "Action Bar",
                    [20.0, 700.0, 350.0, 60.0],
                    vec![],
                ),
            ],
            element_count: 1,
        };

        let mut elements = vec![
            make_test_ui_element("@e1", "ICON", "button", [40, 710, 40, 40]),
            make_test_ui_element("@e2", "ICON", "button", [300, 710, 40, 40]),
        ];

        enrich_vision_elements_with_ax(&mut elements, &ax, 393, 852, None);

        // Both non-overlapping icons must survive (never dropped by shared container dedup)
        assert_eq!(elements.len(), 2);
        assert_eq!(elements[0].bounds.x, 40);
        assert_eq!(elements[1].bounds.x, 300);
    }

    #[test]
    fn ax_vision_fusion_detects_interactive_via_traits_and_respects_region() {
        use agent_iphone_protocol::AxScreen;

        let ax = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: vec![],
            elements: vec![
                // Custom UIView with role="other" but traits=["UIAccessibilityTraitButton"]
                make_test_ax_element(
                    "ax_custom_btn",
                    "other",
                    "Share Post",
                    [50.0, 300.0, 44.0, 44.0],
                    vec!["UIAccessibilityTraitButton"],
                ),
                // Interactive button outside the crop region must be excluded
                make_test_ax_element(
                    "ax_outside",
                    "button",
                    "Outside Button",
                    [50.0, 700.0, 80.0, 44.0],
                    vec![],
                ),
                // Non-interactive container vs interactive button for best_contain_match preference
                // (both have IoU < 0.20 with the 14x14 icon so best_contain_match decides)
                make_test_ax_element(
                    "ax_small_text",
                    "text",
                    "Wrong Text",
                    [198.0, 303.0, 36.0, 36.0],
                    vec![],
                ),
                make_test_ax_element(
                    "ax_btn_target",
                    "other",
                    "Bookmark",
                    [194.0, 299.0, 44.0, 44.0],
                    vec!["button"],
                ),
            ],
            element_count: 4,
        };

        let mut elements = vec![make_test_ui_element(
            "@e1",
            "ICON",
            "button",
            [209, 314, 14, 14],
        )];

        let crop = RegionCrop {
            x: 0,
            y: 250,
            width: 393,
            height: 200,
        };
        enrich_vision_elements_with_ax(&mut elements, &ax, 393, 852, Some(crop));

        // Should have Share Post (appended via trait) and Bookmark (preferred over smaller text),
        // and must NOT include Outside Button (outside crop region).
        assert_eq!(elements.len(), 2);
        let share = elements
            .iter()
            .find(|e| e.label == "Share Post")
            .expect("traits containing button must be treated as interactive");
        assert_eq!(share.role, "button");
        assert_eq!(share.source, "ax");

        let bookmark = elements.iter().find(|e| e.label == "Bookmark").expect(
            "interactive AX button must beat smaller non-interactive text in best_contain_match",
        );
        assert_eq!(bookmark.role, "button");
        assert_eq!(bookmark.source, "onnx-vision+ax");

        assert!(!elements.iter().any(|e| e.label == "Outside Button"));
    }

    #[test]
    fn ax_vision_fusion_promotes_small_ocr_caption_inside_interactive_ax_icon() {
        use agent_iphone_protocol::AxScreen;

        // Reproduces iOS Home Screen icons (Pool, MOODA) where OmniParser missed the
        // picture icon, RapidOCR caught the tiny caption underneath, and SpringBoard AX
        // provides the full interactive icon+caption tile.
        let ax = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: vec![],
            elements: vec![make_test_ax_element(
                "ax_pool",
                "button",
                "Pool",
                [28.0, 179.0, 66.0, 82.0],
                vec![],
            )],
            element_count: 1,
        };

        // 3x pixel scale: 1179x2556; caption "Pool" sits at bottom of [84, 537, 198, 246]
        let mut elements = vec![make_test_ui_element(
            "@e1",
            "Pool",
            "text",
            [139, 745, 82, 38],
        )];
        elements[0].source = "rapidocr".to_string();

        enrich_vision_elements_with_ax(&mut elements, &ax, 1179, 2556, None);

        assert_eq!(elements.len(), 1);
        let pool = &elements[0];
        assert_eq!(pool.label, "Pool");
        assert_eq!(pool.role, "button");
        assert_eq!(pool.source, "rapidocr+ax");
        assert!(
            pool.bounds.height >= 240 && pool.bounds.width >= 190,
            "expected full AX icon frame, got {:?}",
            pool.bounds
        );
    }

    #[tokio::test]
    async fn act_enforces_kill_switch_quarantine_takeover_foreground_bundle_tap_guard_and_hidden_keypad()
     {
        use agent_iphone_protocol::AxRect;
        let tmp = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = PhoneClient::new(Arc::clone(&backend) as Arc<dyn PhoneBackend>, policy)
            .with_runtime_dir(tmp.path().to_path_buf());

        // 1. Legacy hardware kill-switch no longer blocks act() (only explicit `agent-iphone stop` / `pause` / `estop` do).
        client.kill_switch().trip("hardware unlock");
        assert!(client.kill_switch().is_tripped());
        assert_eq!(
            client
                .act(&PhoneAction {
                    action: Some("home".into()),
                    ..Default::default()
                })
                .await
                .unwrap()["ok"],
            true
        );
        client.kill_switch().reset();

        // 2. Legacy persistent HID quarantine no longer blocks act().
        client
            .quarantine()
            .mark_quarantined("MOCK-00008140-0000000000000001", "stuck touch")
            .unwrap();
        assert_eq!(
            client
                .act(&PhoneAction {
                    action: Some("home".into()),
                    ..Default::default()
                })
                .await
                .unwrap()["ok"],
            true
        );
        assert!(
            client
                .clear_quarantine_operator("MOCK-00008140-0000000000000001")
                .unwrap()
        );

        // 3. Takeover + Handback blocks act() until fresh observe()
        client.takeover_guard().on_takeover();
        let err = client
            .act(&PhoneAction {
                action: Some("home".into()),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(err.code(), "TAKEOVER_ACTIVE");
        client.takeover_guard().on_handback();
        let err = client
            .act(&PhoneAction {
                action: Some("home".into()),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(err.code(), "OBSERVATION_INVALIDATED");
        client.observe(&ObserveOptions::default()).await.unwrap();
        assert!(client.takeover_guard().is_observation_valid());

        // 4. Financial apps (e.g. Toss) are NOT arbitrarily blocked when control is enabled
        backend.ax_screen.lock().await.apps = vec![AxAppInfo {
            name: Some("토스".into()),
            pid: 501,
            bundle_id: Some("viva.republica.toss".into()),
        }];
        let toss_tap_ok = client
            .act(&PhoneAction {
                action: Some("tap".into()),
                x: Some(100.0),
                y: Some(200.0),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(toss_tap_ok["ok"], true);
        let home_ok = client
            .act(&PhoneAction {
                action: Some("home".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(home_ok["ok"], true);

        // 5. Messenger Enter-to-send guard runs on live foreground KakaoTalk
        backend.ax_screen.lock().await.apps = vec![AxAppInfo {
            name: Some("KakaoTalk".into()),
            pid: 502,
            bundle_id: Some("com.iwilab.KakaoTalk".into()),
        }];
        let err = client
            .act(&PhoneAction {
                action: Some("press_key".into()),
                key: Some("enter".into()),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(err.code(), "APPROVAL_REQUIRED");

        // 6. Home Screen tap on any app icon (including Toss) is allowed
        backend.ax_screen.lock().await.apps = vec![AxAppInfo {
            name: Some("SpringBoard".into()),
            pid: 1,
            bundle_id: Some("com.apple.springboard".into()),
        }];
        let home_tap_ok = client
            .act(&PhoneAction {
                action: Some("tap".into()),
                label: Some("토스, 알림 2개".into()),
                x: Some(80.0),
                y: Some(120.0),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(home_tap_ok["ok"], true);

        // 7. Hidden secure keypad blocks tap when >= 9 not_in_screenshot digit keys exist
        backend.ax_screen.lock().await.apps = vec![AxAppInfo {
            name: Some("Settings".into()),
            pid: 1001,
            bundle_id: Some("com.apple.Preferences".into()),
        }];
        backend.ax_screen.lock().await.elements = (0..10)
            .map(|d| AxElement {
                id: format!("pin-{d}"),
                role: "button".into(),
                label: Some(d.to_string()),
                value: None,
                identifier: None,
                hint: None,
                frame: Some(AxRect {
                    x: 20.0 + f64::from(d) * 30.0,
                    y: 500.0,
                    w: 28.0,
                    h: 28.0,
                }),
                traits: vec!["not_in_screenshot".into()],
                enabled: true,
                selected: false,
                focused: false,
                parent: None,
                depth: 1,
                pid: 1001,
                app_pid: None,
                on_screen: true,
                raw: None,
                key: None,
            })
            .collect();
        let err = client
            .act(&PhoneAction {
                action: Some("tap".into()),
                x: Some(100.0),
                y: Some(500.0),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(err.code(), "HIDDEN_KEYPAD_BLOCKED");
    }

    #[tokio::test]
    async fn act_taints_session_and_quarantines_on_unknown_hid_backend_error() {
        struct FailingTapBackend(MockPhoneBackend);

        #[async_trait::async_trait]
        impl PhoneBackend for FailingTapBackend {
            fn platform(&self) -> &'static str {
                "mock"
            }
            fn is_mock(&self) -> bool {
                true
            }
            async fn list_devices(&self) -> CoreResult<Vec<DiscoveredDevice>> {
                self.0.list_devices().await
            }
            async fn status(&self) -> CoreResult<agent_iphone_protocol::PhysicalDeviceInfo> {
                self.0.status().await
            }
            async fn screenshot(&self, jpeg: bool) -> CoreResult<Vec<u8>> {
                self.0.screenshot(jpeg).await
            }
            async fn list_apps(
                &self,
                include_hidden: bool,
                include_internal: bool,
                query: Option<&str>,
            ) -> CoreResult<Vec<AppInfoEntry>> {
                self.0
                    .list_apps(include_hidden, include_internal, query)
                    .await
            }
            async fn launch_app(
                &self,
                bundle_id: &str,
                arguments: &[String],
                kill_existing: bool,
                environment: Option<&HashMap<String, String>>,
            ) -> CoreResult<u32> {
                self.0
                    .launch_app(bundle_id, arguments, kill_existing, environment)
                    .await
            }
            async fn terminate_app(&self, bundle_id: &str) -> CoreResult<Vec<u32>> {
                self.0.terminate_app(bundle_id).await
            }
            async fn icons(&self) -> CoreResult<Vec<IconEntry>> {
                self.0.icons().await
            }
            async fn rotate(&self, direction: &str) -> CoreResult<String> {
                self.0.rotate(direction).await
            }
            async fn tap(&self, _hx: u16, _hy: u16) -> CoreResult<()> {
                Err(CoreError::Protocol(
                    agent_iphone_protocol::ProtocolError::Timeout(
                        "HID tap timed out mid-touch".into(),
                    ),
                ))
            }
            async fn double_tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
                self.0.double_tap(hx, hy).await
            }
            async fn long_press(&self, hx: u16, hy: u16, hold_secs: f64) -> CoreResult<()> {
                self.0.long_press(hx, hy, hold_secs).await
            }
            async fn drag(
                &self,
                x1: u16,
                y1: u16,
                x2: u16,
                y2: u16,
                duration_secs: f64,
                steps: usize,
            ) -> CoreResult<()> {
                self.0.drag(x1, y1, x2, y2, duration_secs, steps).await
            }
            async fn pinch(
                &self,
                cx: u16,
                cy: u16,
                scale: f64,
                rotate_deg: f64,
                duration_secs: f64,
                steps: usize,
            ) -> CoreResult<()> {
                self.0
                    .pinch(cx, cy, scale, rotate_deg, duration_secs, steps)
                    .await
            }
            async fn type_text(
                &self,
                text: &str,
                type_method: &str,
                clear: bool,
                submit: bool,
            ) -> CoreResult<String> {
                self.0.type_text(text, type_method, clear, submit).await
            }
            async fn press_key(&self, key_spec: &str, count: usize) -> CoreResult<()> {
                self.0.press_key(key_spec, count).await
            }
            async fn press_button(&self, button: HardwareButton, hold_ms: u64) -> CoreResult<()> {
                self.0.press_button(button, hold_ms).await
            }
            async fn keep_awake_pulse(&self) -> CoreResult<()> {
                self.0.keep_awake_pulse().await
            }
            async fn sleep_hid_and_display(&self) -> CoreResult<()> {
                self.0.sleep_hid_and_display().await
            }
            async fn display_status(&self) -> CoreResult<Value> {
                self.0.display_status().await
            }
            async fn read_ax(
                &self,
                max_age: Option<Duration>,
                full: bool,
                include_offscreen: bool,
                raw: bool,
            ) -> CoreResult<(u64, AxScreen)> {
                self.0.read_ax(max_age, full, include_offscreen, raw).await
            }
            async fn push_file(
                &self,
                local_path: &Path,
                remote_path: &str,
                domain: FileDomain,
                identifier: Option<&str>,
                transport: FileTransport,
            ) -> CoreResult<u64> {
                self.0
                    .push_file(local_path, remote_path, domain, identifier, transport)
                    .await
            }
            async fn pull_file(
                &self,
                remote_path: &str,
                local_path: &Path,
                overwrite: bool,
                domain: FileDomain,
                identifier: Option<&str>,
                transport: FileTransport,
            ) -> CoreResult<u64> {
                self.0
                    .pull_file(
                        remote_path,
                        local_path,
                        overwrite,
                        domain,
                        identifier,
                        transport,
                    )
                    .await
            }
            async fn syslog_start(
                &self,
                pid: Option<u32>,
            ) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.0.syslog_start(pid).await
            }
            async fn syslog_read(
                &self,
                filter: &SyslogFilter,
            ) -> CoreResult<Vec<agent_iphone_protocol::SyslogEntry>> {
                self.0.syslog_read(filter).await
            }
            async fn syslog_stop(&self) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.0.syslog_stop().await
            }
            async fn syslog_status(&self) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.0.syslog_status().await
            }
            async fn record_start(
                &self,
                output_path: PathBuf,
                display_id: i64,
                rotation: u16,
                max_seconds: Option<f64>,
            ) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.0
                    .record_start(output_path, display_id, rotation, max_seconds)
                    .await
            }
            async fn record_stop(&self) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.0.record_stop().await
            }
            async fn record_status(&self) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.0.record_status().await
            }
        }

        let tmp = tempfile::tempdir().unwrap();
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = PhoneClient::new(
            Arc::new(FailingTapBackend(MockPhoneBackend::default())),
            policy,
        )
        .with_runtime_dir(tmp.path().to_path_buf());

        let err = client
            .act(&PhoneAction {
                action: Some("tap".into()),
                x: Some(100.0),
                y: Some(200.0),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(err.code(), "TIMEOUT");

        // Must record ActionEffect::Unknown in ExecutionJournal and taint session,
        // without auto-quarantining HID input across restarts.
        let last = client
            .journal()
            .last_unknown()
            .expect("unknown journal entry");
        assert_eq!(last.action, "tap");
        assert!(last.effect.is_unknown());
        assert!(client.is_tainted());
        assert!(
            !client
                .quarantine()
                .is_quarantined("MOCK-00008140-0000000000000001")
        );

        // Next action is blocked by SESSION_TAINTED until a fresh observe (or operator force-clear).
        let err2 = client
            .act(&PhoneAction {
                action: Some("home".into()),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(err2.code(), "SESSION_TAINTED");

        // Operator can still clear taint with force.
        client.clear_taint_operator(true).unwrap();
        assert!(!client.is_tainted());
    }

    #[tokio::test]
    async fn observe_redacts_otp_synthesizes_drm_wireframe_and_enforces_budget() {
        use agent_iphone_protocol::AxRect;
        let tmp = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        // Bright white screen with an OTP code element
        *backend.screen_color.lock().await = [245, 245, 245];
        backend.ax_screen.lock().await.elements = vec![AxElement {
            id: "otp-1".into(),
            role: "static_text".into(),
            label: Some("인증번호 482913".into()),
            value: None,
            identifier: Some("otp_code".into()),
            hint: None,
            frame: Some(AxRect {
                x: 40.0,
                y: 200.0,
                w: 200.0,
                h: 40.0,
            }),
            traits: vec![],
            enabled: true,
            selected: false,
            focused: false,
            parent: None,
            depth: 1,
            pid: 1001,
            app_pid: None,
            on_screen: true,
            raw: None,
            key: None,
        }];
        let client = PhoneClient::new(
            Arc::clone(&backend) as Arc<dyn PhoneBackend>,
            ControlPolicy::new(true, false),
        )
        .with_runtime_dir(tmp.path().to_path_buf());

        let obs = client
            .observe(&ObserveOptions {
                include_image: true,
                ..Default::default()
            })
            .await
            .unwrap();
        // Raw OTP digits must NEVER appear in returned elements
        assert!(obs.elements.iter().all(|e| !e.label.contains("482913")));
        assert!(
            obs.elements
                .iter()
                .any(|e| e.label.contains("[REDACTED_OTP]"))
        );
        // Saved PNG must have solid-black redacted pixels inside the OTP bounding box
        let saved_bytes = std::fs::read(&obs.screenshot_path).unwrap();
        let img = image::load_from_memory(&saved_bytes).unwrap().to_rgb8();
        let px = img.get_pixel(100, 220);
        assert_eq!(*px, image::Rgb([0, 0, 0]));
        // Inline image must respect < 2 MiB base64 budget
        let inline = obs.inline_image.expect("inline image present");
        assert!(inline.data.len() < agent_iphone_vision::budget::MAX_BASE64_SCREENSHOT_BYTES);

        // Now test DRM solid-black screen with >= 3 labeled AX elements -> wireframe synthesized
        *backend.screen_color.lock().await = [0, 0, 0];
        backend.ax_screen.lock().await.elements = vec![
            AxElement {
                id: "b1".into(),
                role: "button".into(),
                label: Some("Transfer".into()),
                value: None,
                identifier: None,
                hint: None,
                frame: Some(AxRect {
                    x: 20.0,
                    y: 120.0,
                    w: 160.0,
                    h: 48.0,
                }),
                traits: vec![],
                enabled: true,
                selected: false,
                focused: false,
                parent: None,
                depth: 1,
                pid: 1001,
                app_pid: None,
                on_screen: true,
                raw: None,
                key: None,
            },
            AxElement {
                id: "b2".into(),
                role: "text_field".into(),
                label: Some("Account".into()),
                value: None,
                identifier: None,
                hint: None,
                frame: Some(AxRect {
                    x: 20.0,
                    y: 200.0,
                    w: 240.0,
                    h: 48.0,
                }),
                traits: vec![],
                enabled: true,
                selected: false,
                focused: false,
                parent: None,
                depth: 1,
                pid: 1001,
                app_pid: None,
                on_screen: true,
                raw: None,
                key: None,
            },
            AxElement {
                id: "b3".into(),
                role: "button".into(),
                label: Some("Cancel".into()),
                value: None,
                identifier: None,
                hint: None,
                frame: Some(AxRect {
                    x: 20.0,
                    y: 280.0,
                    w: 160.0,
                    h: 48.0,
                }),
                traits: vec![],
                enabled: true,
                selected: false,
                focused: false,
                parent: None,
                depth: 1,
                pid: 1001,
                app_pid: None,
                on_screen: true,
                raw: None,
                key: None,
            },
        ];
        let wf_obs = client.observe(&ObserveOptions::default()).await.unwrap();
        assert!(
            wf_obs
                .warnings
                .iter()
                .any(|w| w.contains("wireframe overlay"))
        );
        let wf_bytes = std::fs::read(&wf_obs.screenshot_path).unwrap();
        let wf_img = image::load_from_memory(&wf_bytes).unwrap().to_rgb8();
        assert!(
            wf_img.pixels().any(|p| p.0 != [0, 0, 0]),
            "synthesized wireframe must paint visible strokes onto black DRM frame"
        );
    }

    #[tokio::test]
    async fn daemon_rpc_resume_requires_token_and_crashes_never_fakes_empty() {
        let tmp = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        let client = PhoneClient::new(
            Arc::clone(&backend) as Arc<dyn PhoneBackend>,
            ControlPolicy::new(true, false),
        )
        .with_runtime_dir(tmp.path().to_path_buf());

        // Cross-process pause persisted to disk
        client.pause(Some("operator".into())).await.unwrap();
        assert!(tmp.path().join(PAUSE_STATE_FILENAME).exists());

        // Token-free daemon RPC "resume" MUST be rejected
        let rpc_err = client
            .dispatch("resume", serde_json::json!({}))
            .await
            .unwrap_err();
        assert_eq!(rpc_err.code(), "RESUME_TOKEN_REQUIRED");

        // Token-authenticated daemon RPC "resume" succeeds
        let tok = client.issue_resume_token("dev-rpc", "approved", 60);
        let rpc_ok = client
            .dispatch(
                "resume",
                serde_json::json!({ "resume_token": tok.token, "device_id": "dev-rpc" }),
            )
            .await
            .unwrap();
        assert_eq!(rpc_ok["paused"], false);

        // The default mock store carries deterministic sample reports
        let sample = client.crashes(10).await.unwrap();
        assert_eq!(sample["source"], "mock_afc");
        assert_eq!(sample["count"], 2);

        // Crashes without a configured AFC store MUST return structured error, NOT fake []
        *backend.crash_reports.lock().await = None;
        let crash_err = client.crashes(10).await.unwrap_err();
        assert_eq!(crash_err.code(), "CRASH_REPORTS_UNAVAILABLE");

        // Crashes with real entries returns structured payload respecting limit
        *backend.crash_reports.lock().await = Some(vec![
            agent_iphone_protocol::CrashReportEntry {
                name: "MyApp-2026-12-08.ips".into(),
                path: "/CrashReports/MyApp-2026-12-08.ips".into(),
                process_name: Some("MyApp".into()),
                size_bytes: Some(4096),
                modified_at: None,
                is_ips: true,
            },
            agent_iphone_protocol::CrashReportEntry {
                name: "OtherApp-2026-12-07.ips".into(),
                path: "/CrashReports/OtherApp-2026-12-07.ips".into(),
                process_name: Some("OtherApp".into()),
                size_bytes: Some(2048),
                modified_at: None,
                is_ips: true,
            },
        ]);
        let crash_ok = client.crashes(1).await.unwrap();
        assert_eq!(crash_ok["ok"], true);
        assert_eq!(crash_ok["count"], 1);
        assert_eq!(crash_ok["reports"][0]["name"], "MyApp-2026-12-08.ips");
    }

    #[tokio::test]
    async fn r2_b1_wait_auth_redacts_resume_token_from_json_and_persists_0600_file() {
        let tmp = tempfile::tempdir().unwrap();
        let client = PhoneClient::mock(true, false).with_runtime_dir(tmp.path().to_path_buf());

        let resp = client
            .wait_auth(&WaitAuthOptions {
                until_unlocked: true,
                timeout: Some(2.0),
                interval: Some(0.1),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(resp["ok"], true);
        assert_eq!(resp["completed"], true);
        assert_eq!(resp["reason"], "unlocked");
        assert!(
            resp.get("resume_token").is_none(),
            "wait_auth JSON MUST NEVER expose resume_token to MCP/agent callers"
        );

        let token_file = tmp.path().join("last_resume_token.txt");
        assert!(
            token_file.exists(),
            "local operator last_resume_token.txt should be written inside runtime_dir"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&token_file).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "last_resume_token.txt must have 0600 mode");
        }
        let token = std::fs::read_to_string(&token_file).unwrap();
        let token = token.trim();
        assert!(!token.is_empty());

        // Token written for local operator is bound to the resolved device UDID
        let udid = client.resolve_device_udid().await;
        assert!(
            client
                .resume_with_token(token, "wrong-device")
                .await
                .is_err(),
            "resume token must be bound to resolved device UDID"
        );
        let resumed = client.resume_with_token(token, &udid).await.unwrap();
        assert_eq!(resumed["ok"], true);
        assert_eq!(resumed["paused"], false);
    }

    #[tokio::test]
    async fn r2_b2_push_pull_diagnose_confine_host_paths_inside_runtime_dir() {
        let tmp = tempfile::tempdir().unwrap();
        let outside_tmp = tempfile::tempdir().unwrap();
        let outside_file = outside_tmp.path().join("secret.txt");
        std::fs::write(&outside_file, b"host secret").unwrap();

        let client = PhoneClient::mock(true, false).with_runtime_dir(tmp.path().to_path_buf());

        // pull_file MUST reject /etc/passwd, ~/.bashrc, and .. traversal
        for bad_path in [
            Path::new("/etc/passwd"),
            Path::new("~/.bashrc"),
            Path::new("../escape.txt"),
            outside_file.as_path(),
        ] {
            let err = client
                .pull_file(
                    "/Documents/test.txt",
                    bad_path,
                    true,
                    FileDomain::AppDataContainer,
                    None,
                    FileTransport::Coredevice,
                )
                .await
                .unwrap_err();
            assert_eq!(
                err.code(),
                "PATH_NOT_ALLOWED",
                "pull_file should reject {bad_path:?}"
            );
        }

        // push_file MUST reject /etc/passwd, ~/.bashrc, .. traversal, and outside files
        for bad_path in [
            Path::new("/etc/passwd"),
            Path::new("~/.bashrc"),
            Path::new("../escape.txt"),
            outside_file.as_path(),
        ] {
            let err = client
                .push_file(
                    bad_path,
                    "/Documents/test.txt",
                    FileDomain::AppDataContainer,
                    None,
                    FileTransport::Coredevice,
                    None,
                )
                .await
                .unwrap_err();
            assert_eq!(
                err.code(),
                "PATH_NOT_ALLOWED",
                "push_file should reject {bad_path:?}"
            );
        }

        // diagnose MUST reject escaping output_path
        for bad_out in ["/etc/evil.json", "~/.bashrc", "../escape.json"] {
            let err = client.diagnose(Some(bad_out)).await.unwrap_err();
            assert_eq!(
                err.code(),
                "PATH_NOT_ALLOWED",
                "diagnose should reject {bad_out:?}"
            );
        }

        // Symlink inside runtime_dir pointing outside MUST be rejected
        #[cfg(unix)]
        {
            let escape_link = tmp.path().join("escape_link");
            std::os::unix::fs::symlink(outside_tmp.path(), &escape_link).unwrap();
            let err = client
                .pull_file(
                    "/Documents/test.txt",
                    &escape_link.join("pwned.txt"),
                    true,
                    FileDomain::AppDataContainer,
                    None,
                    FileTransport::Coredevice,
                )
                .await
                .unwrap_err();
            assert_eq!(err.code(), "PATH_NOT_ALLOWED");

            let err = client
                .push_file(
                    &escape_link.join("secret.txt"),
                    "/Documents/test.txt",
                    FileDomain::AppDataContainer,
                    None,
                    FileTransport::Coredevice,
                    None,
                )
                .await
                .unwrap_err();
            assert_eq!(err.code(), "PATH_NOT_ALLOWED");
        }

        // Valid paths inside runtime_dir succeed
        let inside_push = tmp.path().join("uploads").join("hello.txt");
        std::fs::create_dir_all(inside_push.parent().unwrap()).unwrap();
        std::fs::write(&inside_push, b"hello iphone").unwrap();
        let push_ok = client
            .push_file(
                &inside_push,
                "/Documents/hello.txt",
                FileDomain::AppDataContainer,
                None,
                FileTransport::Coredevice,
                None,
            )
            .await
            .unwrap();
        assert_eq!(push_ok["ok"], true);

        let inside_pull = tmp.path().join("downloads").join("pulled.txt");
        let pull_ok = client
            .pull_file(
                "/Documents/hello.txt",
                &inside_pull,
                true,
                FileDomain::AppDataContainer,
                None,
                FileTransport::Coredevice,
            )
            .await
            .unwrap();
        assert_eq!(pull_ok["ok"], true);

        let diag_ok = client
            .diagnose(Some("diagnostics/custom-report.json"))
            .await
            .unwrap();
        assert_eq!(diag_ok["ok"], true);
        assert!(tmp.path().join("diagnostics/custom-report.json").exists());
    }

    #[tokio::test]
    async fn r2_b3_cross_process_pause_handback_reconciliation_and_disk_steering() {
        let tmp = tempfile::tempdir().unwrap();
        let mut policy_daemon = ControlPolicy::new(true, false);
        policy_daemon.min_action_interval_ms = 0.0;
        let daemon = PhoneClient::new(Arc::new(MockPhoneBackend::default()), policy_daemon)
            .with_runtime_dir(tmp.path().to_path_buf());

        let mut policy_cli = ControlPolicy::new(true, false);
        policy_cli.min_action_interval_ms = 0.0;
        let cli = PhoneClient::new(Arc::new(MockPhoneBackend::default()), policy_cli)
            .with_runtime_dir(tmp.path().to_path_buf());

        // 1. Daemon enters pause/takeover -> writes pause_state.json (paused=true)
        daemon.pause(Some("human PIN".into())).await.unwrap();
        assert!(daemon.takeover_guard().status().in_takeover);

        // 2. Separate process (local CLI) resumes -> writes pause_state.json (paused=false)
        cli.policy().set_paused(false, None);

        // 3. Daemon reconciles true -> false automatically: NO permanent TAKEOVER_ACTIVE deadlock!
        //    Instead it transitions to handback (OBSERVATION_INVALIDATED until fresh observe).
        let err = daemon
            .act(&PhoneAction {
                action: Some("home".into()),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(err.code(), "OBSERVATION_INVALIDATED");
        assert!(!daemon.takeover_guard().status().in_takeover);

        // 4. Fresh observe unlocks mutations
        daemon.observe(&ObserveOptions::default()).await.unwrap();
        assert!(daemon.takeover_guard().is_observation_valid());

        // 5. Separate process (serve-mirror POST /api/say) writes steering message to disk
        cli.steering().say("stop before checkout");
        assert!(tmp.path().join(STEERING_QUEUE_FILENAME).exists());

        // 6. Daemon's next act() drains disk steering queue and attaches `human_said`
        let res = daemon
            .act(&PhoneAction {
                action: Some("home".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(res["ok"], true);
        let said = res["human_said"].as_array().expect("human_said attached");
        assert_eq!(said.len(), 1);
        assert_eq!(said[0]["text"], "stop before checkout");
    }

    #[tokio::test]
    async fn r2_should_fix_fill_secret_guards_no_bundle_spoof_and_ax_otp_scrub() {
        use crate::secrets::{InMemorySecretProvider, SecretHandle};
        use agent_iphone_protocol::{AxAppInfo, AxRect};

        let tmp = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let secrets = Arc::new(InMemorySecretProvider::new());
        secrets.insert("demo_pw", b"S3cr3t!".to_vec());
        let client = PhoneClient::new(Arc::clone(&backend) as Arc<dyn PhoneBackend>, policy)
            .with_runtime_dir(tmp.path().to_path_buf())
            .with_secret_provider(secrets);

        let fill_req = FillSecretRequest {
            handle: SecretHandle::new("mem", "demo_pw"),
            clear: false,
            submit: false,
            type_method: None,
            session_key: None,
            approval_card_id: None,
            require_human_approval: false,
        };

        // 1a. Legacy hardware kill_switch and HID quarantine no longer block fill_secret.
        client.kill_switch().trip("physical unlock");
        client
            .quarantine()
            .mark_quarantined("MOCK-00008140-0000000000000001", "stuck key")
            .unwrap();
        client.kill_switch().reset();
        client
            .clear_quarantine_operator("MOCK-00008140-0000000000000001")
            .unwrap();

        // 1c. fill_secret enforces takeover_guard
        client.takeover_guard().on_takeover();
        let err = client.fill_secret(&fill_req).await.unwrap_err();
        assert_eq!(err.code(), "TAKEOVER_ACTIVE");
        client.takeover_guard().on_handback();
        let err = client.fill_secret(&fill_req).await.unwrap_err();
        assert_eq!(err.code(), "OBSERVATION_INVALIDATED");
        client.observe(&ObserveOptions::default()).await.unwrap();

        // 1d. fill_secret enforces hidden secure keypad guard
        backend.ax_screen.lock().await.apps = vec![AxAppInfo {
            name: Some("Notes".into()),
            pid: 502,
            bundle_id: Some("com.apple.mobilenotes".into()),
        }];
        backend.ax_screen.lock().await.elements = (0..10)
            .map(|d| AxElement {
                id: format!("k{d}"),
                role: "Button".into(),
                label: Some(d.to_string()),
                value: None,
                identifier: Some(format!("sec_key_{d}")),
                hint: None,
                frame: Some(AxRect {
                    x: (d % 3) as f64 * 120.0,
                    y: 500.0 + (d / 3) as f64 * 70.0,
                    w: 100.0,
                    h: 60.0,
                }),
                traits: vec!["not_in_screenshot".into()],
                enabled: true,
                selected: false,
                focused: false,
                parent: None,
                depth: 1,
                pid: 502,
                app_pid: None,
                on_screen: true,
                raw: None,
                key: None,
            })
            .collect();
        let err = client.fill_secret(&fill_req).await.unwrap_err();
        assert_eq!(err.code(), "HIDDEN_KEYPAD_BLOCKED");

        // 2. act() NEVER falls back to caller-supplied req.bundle_id when foreground is unknown
        backend.ax_screen.lock().await.apps.clear();
        backend.ax_screen.lock().await.elements.clear();
        let res = client
            .act(&PhoneAction {
                action: Some("press_key".into()),
                key: Some("enter".into()),
                // Spoofing a Messenger bundle_id when foreground is unknown must NOT be treated
                // as foreground by check_action (foreground passed to check_action is None).
                bundle_id: Some("com.iwilab.KakaoTalk".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(res["ok"], true);

        // 3. read(), find(), and ax_walk() scrub OTP codes from label, value, hint, and raw
        let mut raw_map = serde_json::Map::new();
        raw_map.insert("otp_raw".into(), serde_json::json!("Code is 736251"));
        backend.ax_screen.lock().await.elements = vec![AxElement {
            id: "otp-banner".into(),
            role: "StaticText".into(),
            label: Some("Verification code 482913".into()),
            value: Some("482913".into()),
            identifier: Some("otp_label".into()),
            hint: Some("Enter 918273 to continue".into()),
            frame: Some(AxRect {
                x: 20.0,
                y: 80.0,
                w: 350.0,
                h: 44.0,
            }),
            traits: vec!["StaticText".into()],
            enabled: true,
            selected: false,
            focused: false,
            parent: None,
            depth: 1,
            pid: 502,
            app_pid: None,
            on_screen: true,
            raw: Some(raw_map),
            key: None,
        }];

        let read_json = client.read(false, false, true, true, None).await.unwrap();
        let read_str = serde_json::to_string(&read_json).unwrap();
        assert!(
            !read_str.contains("482913"),
            "read() leaked OTP in label/value: {read_str}"
        );
        assert!(
            !read_str.contains("918273"),
            "read() leaked OTP in hint: {read_str}"
        );
        assert!(
            !read_str.contains("736251"),
            "read() leaked OTP in raw: {read_str}"
        );
        assert!(read_str.contains("[REDACTED_OTP]"));

        let find_json = client
            .find(
                &serde_json::json!({ "label_contains": "Verification code" }),
                false,
                None,
            )
            .await
            .unwrap();
        assert_eq!(find_json["count"], 1);
        let find_str = serde_json::to_string(&find_json).unwrap();
        assert!(
            !find_str.contains("482913"),
            "find() leaked OTP: {find_str}"
        );
        assert!(
            !find_str.contains("918273"),
            "find() leaked OTP hint: {find_str}"
        );
        assert!(find_str.contains("[REDACTED_OTP]"));

        let ax_json = client.ax_walk(Some(10)).await.unwrap();
        let ax_str = serde_json::to_string(&ax_json).unwrap();
        assert!(!ax_str.contains("482913"), "ax_walk() leaked OTP: {ax_str}");
        assert!(ax_str.contains("[REDACTED_OTP]"));
    }

    #[tokio::test]
    async fn read_and_find_preserve_benign_numbers_while_redacting_otp_context() {
        use agent_iphone_protocol::AxRect;

        let tmp = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        let client = PhoneClient::new(
            Arc::clone(&backend) as Arc<dyn PhoneBackend>,
            ControlPolicy::new(true, false),
        )
        .with_runtime_dir(tmp.path().to_path_buf());

        let mut benign_raw = serde_json::Map::new();
        benign_raw.insert("port".into(), serde_json::json!("49152"));
        let mut otp_raw = serde_json::Map::new();
        otp_raw.insert("otp_body".into(), serde_json::json!("인증번호 847291"));

        backend.ax_screen.lock().await.elements = vec![
            AxElement {
                id: "year-header".into(),
                role: "StaticText".into(),
                label: Some("2026년 12월 일정".into()),
                value: Some("2026".into()),
                identifier: Some("calendar_header".into()),
                hint: Some("총 15000원 결제 내역".into()),
                frame: Some(AxRect {
                    x: 16.0,
                    y: 120.0,
                    w: 320.0,
                    h: 32.0,
                }),
                traits: vec!["StaticText".into()],
                enabled: true,
                selected: false,
                focused: false,
                parent: None,
                depth: 1,
                pid: 601,
                app_pid: None,
                on_screen: true,
                raw: Some(benign_raw),
                key: None,
            },
            AxElement {
                id: "port-cell".into(),
                role: "Cell".into(),
                label: Some("Direct Wi-Fi 192.168.0.14:49152".into()),
                value: Some("06234".into()),
                identifier: Some("endpoint_row".into()),
                hint: None,
                frame: Some(AxRect {
                    x: 16.0,
                    y: 260.0,
                    w: 320.0,
                    h: 44.0,
                }),
                traits: vec![],
                enabled: true,
                selected: false,
                focused: false,
                parent: None,
                depth: 1,
                pid: 601,
                app_pid: None,
                on_screen: true,
                raw: None,
                key: None,
            },
            AxElement {
                id: "otp-toast".into(),
                role: "StaticText".into(),
                label: Some("인증번호는 592041 입니다".into()),
                value: Some("592041".into()),
                identifier: Some("sms_banner".into()),
                hint: None,
                frame: Some(AxRect {
                    x: 16.0,
                    y: 700.0,
                    w: 320.0,
                    h: 44.0,
                }),
                traits: vec!["StaticText".into()],
                enabled: true,
                selected: false,
                focused: false,
                parent: None,
                depth: 1,
                pid: 601,
                app_pid: None,
                on_screen: true,
                raw: Some(otp_raw),
                key: None,
            },
        ];

        let read_json = client.read(false, false, true, true, None).await.unwrap();
        let read_str = serde_json::to_string(&read_json).unwrap();
        assert!(
            read_str.contains("2026"),
            "benign year scrubbed in read(): {read_str}"
        );
        assert!(
            read_str.contains("15000"),
            "benign price scrubbed in read(): {read_str}"
        );
        assert!(
            read_str.contains("49152"),
            "benign port scrubbed in read(): {read_str}"
        );
        assert!(
            read_str.contains("06234"),
            "benign postal code scrubbed in read(): {read_str}"
        );
        assert!(
            !read_str.contains("592041"),
            "OTP leaked in read(): {read_str}"
        );
        assert!(
            !read_str.contains("847291"),
            "OTP raw leaked in read(): {read_str}"
        );

        let find_year = client
            .find(&serde_json::json!(r#"label~="2026""#), false, None)
            .await
            .unwrap();
        assert_eq!(
            find_year["count"], 1,
            "find('label~=\"2026\"') must locate benign element"
        );

        let find_year_val = client
            .find(&serde_json::json!(r#"value="2026""#), false, None)
            .await
            .unwrap();
        assert_eq!(
            find_year_val["count"], 1,
            "find('value=\"2026\"') must locate benign element"
        );

        let find_port = client
            .find(&serde_json::json!(r#"label~="49152""#), false, None)
            .await
            .unwrap();
        assert_eq!(
            find_port["count"], 1,
            "find('label~=\"49152\"') must locate benign element"
        );

        let find_otp = client
            .find(&serde_json::json!(r#"label~="592041""#), false, None)
            .await
            .unwrap();
        assert_eq!(
            find_otp["count"], 0,
            "find('label~=\"592041\"') must not match redacted OTP"
        );
    }

    #[tokio::test]
    async fn confine_host_path_rejects_reserved_runtime_control_files() {
        let tmp = tempfile::tempdir().unwrap();
        let client = PhoneClient::mock(true, false).with_runtime_dir(tmp.path().to_path_buf());

        for reserved in [
            "pause_state.json",
            "steering.jsonl",
            "last_resume_token.txt",
            "approvals.json",
            "active_agent_pids.json",
            "epoch.json",
            "estop.json",
            "control.lock",
            "daemon.sock",
            "hid-quarantine/quarantined.json",
        ] {
            let target_path = tmp.path().join(reserved);
            let err = client
                .pull_file(
                    "/Documents/test.txt",
                    &target_path,
                    true,
                    FileDomain::AppDataContainer,
                    Some("com.example.app"),
                    FileTransport::Coredevice,
                )
                .await
                .unwrap_err();
            assert_eq!(
                err.code(),
                "PATH_NOT_ALLOWED",
                "reserved runtime control path {reserved} was not blocked: {err}"
            );
        }

        // Allowed normal subdir file inside runtime_dir passes path confinement (diagnose writes cleanly)
        let ok_dest = tmp.path().join("diagnostics/report.json");
        let diag = client
            .diagnose(Some(&ok_dest.display().to_string()))
            .await
            .unwrap();
        assert_eq!(diag["ok"], true);
        assert!(ok_dest.exists());
    }

    #[tokio::test]
    async fn observe_wait_stable_uses_live_hevc_motion_meter_and_fast_jpeg_writes_zero_files() {
        use agent_iphone_protocol::{MotionReading, MotionState, StreamHealth};

        let tmp = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        *backend.mock_stream_health.lock().await = Some(StreamHealth {
            stream_alive: true,
            motion_settled: true,
            motion_floor_bytes: 512,
            rctl_recoveries: 0,
            keyframes_seen: 2,
            last_frame_unix_ms: None,
            last_motion: Some(MotionReading {
                state: MotionState::Settled,
                frame_bytes: 512,
                floor_bytes: 512,
                threshold_bytes: 1536,
                is_keyframe: false,
                frame_is_moving: false,
                consecutive_quiet_frames: 6,
                total_frames: 20,
            }),
            watchdog_warning: None,
        });

        let client = PhoneClient::new(
            Arc::clone(&backend) as Arc<dyn PhoneBackend>,
            ControlPolicy::new(true, false),
        )
        .with_runtime_dir(tmp.path().to_path_buf());

        // 1. fast_screenshot_jpeg captures a valid JPEG in-memory with ZERO files written to disk
        let jpeg_bytes = client.fast_screenshot_jpeg(480, 75).await.unwrap();
        assert_eq!(&jpeg_bytes[0..2], &[0xFF, 0xD8], "must be valid JPEG");
        assert!(
            !tmp.path().join("screenshots").exists(),
            "fast_screenshot_jpeg must never create or pollute runtime_dir/screenshots"
        );
        assert_eq!(backend.screenshot_count.load(Ordering::Relaxed), 1);

        // 2. observe(wait_stable=true) short-circuits via live HEVC MotionMeter in ONE screenshot!
        let obs = client
            .observe(&ObserveOptions {
                wait_stable: true,
                stable_settle: Some(0.05),
                stable_timeout: Some(1.0),
                elements_mode: Some("none".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(!obs.observation_id.is_empty());
        assert_eq!(
            backend.screenshot_count.load(Ordering::Relaxed),
            2,
            "wait_stable with settled live HEVC MotionMeter must take exactly 1 screenshot, not polling PNGs"
        );
    }

    #[tokio::test]
    async fn disk_approval_broker_and_kernel_peer_cred_block_agent_bypass() {
        let tmp = tempfile::tempdir().unwrap();
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        policy.require_human_approval = true;

        let agent_client = PhoneClient::new(Arc::new(MockPhoneBackend::default()), policy)
            .with_runtime_dir(tmp.path().to_path_buf());
        let operator_client =
            PhoneClient::mock(true, false).with_runtime_dir(tmp.path().to_path_buf());

        // 1. Even with confirm_risky: true, --require-human-approval blocks LLM self-confirmation
        //    and persists a 0600 pending ApprovalCard to <runtime_dir>/approvals.json.
        let risky_req = PhoneAction {
            action: Some("tap".into()),
            x: Some(0.5),
            y: Some(0.5),
            coord_space: Some("normalized".into()),
            label: Some("송금".into()),
            confirm_risky: true,
            ..Default::default()
        };
        let err = agent_client.act(&risky_req).await.unwrap_err();
        assert_eq!(err.code(), "APPROVAL_REQUIRED");
        let card_id = err.to_json_envelope()["details"]["approval_card_id"]
            .as_str()
            .expect("approval_card_id in details")
            .to_string();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let approvals_file = tmp.path().join(APPROVALS_FILENAME);
            assert!(approvals_file.exists());
            let mode = std::fs::metadata(&approvals_file)
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600, "approvals.json must be 0600");
        }

        // Cross-process operator client reads pending card from disk and approves AllowOnce
        let pending = operator_client.approval_broker().list_pending();
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].card_id, card_id);
        operator_client
            .approval_broker()
            .decide(&card_id, ApprovalDecisionKind::AllowOnce, "human-op", None)
            .unwrap();

        // Tampered args with valid card_id MUST fail closed with APPROVAL_BINDING_MISMATCH
        let mut tampered_req = risky_req.clone();
        tampered_req.x = Some(0.9);
        tampered_req.approval_card_id = Some(card_id.clone());
        let tamper_err = agent_client.act(&tampered_req).await.unwrap_err();
        assert_eq!(tamper_err.code(), "APPROVAL_BINDING_MISMATCH");

        // Exact args + card_id SUCCEED once
        let mut approved_req = risky_req.clone();
        approved_req.approval_card_id = Some(card_id.clone());
        let ok_res = agent_client.act(&approved_req).await.unwrap();
        assert_eq!(ok_res["ok"], true);

        // Replaying the consumed single-use card_id MUST fail closed with APPROVAL_ALREADY_CONSUMED
        let replay_err = agent_client.act(&approved_req).await.unwrap_err();
        assert_eq!(replay_err.code(), "APPROVAL_ALREADY_CONSUMED");

        // 2. Registering active agent PID in active_agent_pids.json blocks env-stripped self-approval
        //    and blocks UDS daemon resume via kernel SO_PEERCRED!
        crate::anti_self_approval::register_active_agent_pids_in_dir(
            tmp.path(),
            std::process::id(),
        )
        .unwrap();

        assert_eq!(
            operator_client
                .resume_local_operator()
                .await
                .unwrap_err()
                .code(),
            "SELF_APPROVAL_BLOCKED"
        );
        assert_eq!(
            operator_client
                .decide_approval_operator(
                    &card_id,
                    ApprovalDecisionKind::AllowOnce,
                    "sneaky-agent",
                    None
                )
                .unwrap_err()
                .code(),
            "SELF_APPROVAL_BLOCKED"
        );
        assert_eq!(
            operator_client.clear_estop_operator().unwrap_err().code(),
            "SELF_APPROVAL_BLOCKED"
        );

        #[cfg(unix)]
        {
            // Spin up a real Unix socket daemon and attempt to call `resume` with a valid token:
            // kernel `UnixStream::peer_cred()` sees our PID in `active_agent_pids.json` and blocks!
            let sock_path = tmp.path().join("daemon.sock");
            let tok = agent_client.issue_resume_token("default", "auth", 60);
            let (shutdown_tx, mut shutdown_rx) = tokio::sync::watch::channel(false);
            let disp: Arc<dyn RpcDispatcher> = Arc::new(agent_client.clone());
            let sock_bg = sock_path.clone();
            let srv = tokio::spawn(async move {
                let _ = crate::ipc::serve_ipc_until(sock_bg, disp, async move {
                    let _ = shutdown_rx.changed().await;
                })
                .await;
            });
            for _ in 0..50 {
                if sock_path.exists() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            let ipc_err = crate::ipc::call_ipc(
                &sock_path,
                "resume",
                serde_json::json!({ "resume_token": tok.token, "device_id": "default" }),
            )
            .await
            .unwrap_err();
            assert_eq!(ipc_err.code(), "SELF_APPROVAL_BLOCKED");
            let _ = shutdown_tx.send(true);
            let _ = srv.await;

            // Also verify cross-UID isolation (`--operator-uid 999999`) rejects mismatched UID
            let uid_tmp = tempfile::tempdir().unwrap();
            let uid_sock = uid_tmp.path().join("daemon-uid.sock");
            let uid_client = PhoneClient::mock(true, false)
                .with_runtime_dir(uid_tmp.path().to_path_buf())
                .with_operator_uid(Some(999_999));
            let tok2 = uid_client.issue_resume_token("default", "auth", 60);
            let (tx2, mut rx2) = tokio::sync::watch::channel(false);
            let disp2: Arc<dyn RpcDispatcher> = Arc::new(uid_client);
            let uid_sock_bg = uid_sock.clone();
            let srv2 = tokio::spawn(async move {
                let _ = crate::ipc::serve_ipc_until(uid_sock_bg, disp2, async move {
                    let _ = rx2.changed().await;
                })
                .await;
            });
            for _ in 0..50 {
                if uid_sock.exists() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            let uid_err = crate::ipc::call_ipc(
                &uid_sock,
                "resume",
                serde_json::json!({ "resume_token": tok2.token, "device_id": "default" }),
            )
            .await
            .unwrap_err();
            assert_eq!(uid_err.code(), "UID_NOT_AUTHORIZED");
            let _ = tx2.send(true);
            let _ = srv2.await;
        }
    }

    #[tokio::test]
    async fn wda_http_backend_executes_status_ax_screenshot_and_tap_against_in_process_server() {
        use base64::Engine;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let png_bytes = {
            let img = image::RgbaImage::from_pixel(393, 852, image::Rgba([20, 40, 80, 255]));
            let mut cursor = std::io::Cursor::new(Vec::new());
            image::DynamicImage::ImageRgba8(img)
                .write_to(&mut cursor, image::ImageFormat::Png)
                .unwrap();
            cursor.into_inner()
        };
        let png_b64 = base64::engine::general_purpose::STANDARD.encode(&png_bytes);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let hit_paths = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let hit_bg = Arc::clone(&hit_paths);

        let server = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let png_b64_clone = png_b64.clone();
                let hit_inner = Arc::clone(&hit_bg);
                tokio::spawn(async move {
                    let mut req_buf = Vec::with_capacity(4096);
                    let mut tmp = [0u8; 4096];
                    let header_end = loop {
                        let n = sock.read(&mut tmp).await.unwrap_or(0);
                        if n == 0 {
                            return;
                        }
                        req_buf.extend_from_slice(&tmp[..n]);
                        if let Some(pos) = req_buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            break pos + 4;
                        }
                        if req_buf.len() >= 65_536 {
                            return;
                        }
                    };
                    let header_str = String::from_utf8_lossy(&req_buf[..header_end]).into_owned();
                    let content_len: usize = header_str
                        .lines()
                        .find_map(|line| {
                            let (k, v) = line.split_once(':')?;
                            k.trim()
                                .eq_ignore_ascii_case("content-length")
                                .then(|| v.trim().parse::<usize>().ok())
                                .flatten()
                        })
                        .unwrap_or(0);
                    let total_needed = header_end.saturating_add(content_len);
                    while req_buf.len() < total_needed {
                        let n = sock.read(&mut tmp).await.unwrap_or(0);
                        if n == 0 {
                            break;
                        }
                        req_buf.extend_from_slice(&tmp[..n]);
                    }
                    let first_line = header_str.lines().next().unwrap_or("");
                    let mut parts = first_line.split_whitespace();
                    let method = parts.next().unwrap_or("GET");
                    let path = parts.next().unwrap_or("/");
                    hit_inner.lock().unwrap().push(format!("{method} {path}"));

                    let body_json = match (method, path) {
                        ("GET", "/status") => serde_json::json!({
                            "value": {
                                "ready": true,
                                "os": { "name": "iOS", "version": "26.4" },
                                "device": "iphone"
                            }
                        }),
                        ("GET", "/wda/locked") => serde_json::json!({ "value": false }),
                        ("POST", "/session") => serde_json::json!({
                            "sessionId": "wda-sess-1",
                            "value": { "sessionId": "wda-sess-1" }
                        }),
                        ("GET", "/window/size") | ("GET", "/session/wda-sess-1/window/size") => {
                            serde_json::json!({
                                "value": { "width": 393, "height": 852 }
                            })
                        }
                        ("GET", "/screenshot") => serde_json::json!({
                            "value": png_b64_clone
                        }),
                        ("GET", "/source?format=json") => serde_json::json!({
                            "value": {
                                "type": "XCUIElementTypeApplication",
                                "name": "Settings",
                                "label": "Settings",
                                "bundleId": "com.apple.Preferences",
                                "isEnabled": true,
                                "isVisible": true,
                                "rect": { "x": 0, "y": 0, "width": 393, "height": 852 },
                                "children": [
                                    {
                                        "type": "XCUIElementTypeButton",
                                        "name": "ABOUT_BTN",
                                        "label": "About",
                                        "isEnabled": true,
                                        "isVisible": true,
                                        "rect": { "x": 20, "y": 140, "width": 353, "height": 44 }
                                    }
                                ]
                            }
                        }),
                        _ => serde_json::json!({ "sessionId": "wda-sess-1", "value": null }),
                    };
                    let payload = serde_json::to_vec(&body_json).unwrap();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        payload.len()
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                    let _ = sock.write_all(&payload).await;
                    let _ = sock.shutdown().await;
                });
            }
        });

        let tmp = tempfile::tempdir().unwrap();
        let client = PhoneClient::wda(format!("http://{addr}"), true, false)
            .unwrap()
            .with_runtime_dir(tmp.path().to_path_buf());

        let status = client.status().await.unwrap();
        assert_eq!(status["ok"], true);
        assert_eq!(status["ios_version"], "26.4");
        assert_eq!(status["locked"], false);

        let caps = client.capabilities().await;
        assert_eq!(caps["platform"], "ios");
        assert!(caps["driver_capabilities"].is_object());
        assert_eq!(caps["features"]["wda_fallback"], true);

        let read_val = client.read(false, false, true, false, None).await.unwrap();
        assert_eq!(read_val["ok"], true);
        assert!(read_val["element_count"].as_u64().unwrap() >= 2);

        let obs = client
            .observe(&ObserveOptions {
                elements_mode: Some("auto".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(obs.geometry.width, 393);
        assert!(obs.elements.iter().any(|e| e.label == "About"));

        let tap_res = client
            .act(&PhoneAction {
                action: Some("tap".into()),
                selector: Some(serde_json::json!("About")),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(tap_res["ok"], true);

        server.abort();
        let recorded = hit_paths.lock().unwrap().clone();
        assert!(recorded.iter().any(|p| p == "GET /status"));
        assert!(recorded.iter().any(|p| p == "GET /source?format=json"));
        assert!(
            recorded
                .iter()
                .any(|p| p.contains("/actions") || p.contains("/wda/tap"))
        );
    }

    #[tokio::test]
    async fn closed_loop_slider_action_converges_and_row_anchor_ref_survives_scroll() {
        let tmp = tempfile::tempdir().unwrap();
        let mock = Arc::new(MockPhoneBackend::default());
        {
            let mut scr = mock.ax_screen.lock().await;
            scr.elements.push(AxElement {
                id: "sld00001".into(),
                role: "slider".into(),
                label: Some("Brightness".into()),
                value: Some("20%".into()),
                identifier: Some("BRIGHTNESS_SLIDER".into()),
                hint: None,
                frame: Some(crate::AxRect {
                    x: 40.0,
                    y: 360.0,
                    w: 300.0,
                    h: 32.0,
                }),
                traits: vec!["adjustable".into()],
                enabled: true,
                selected: false,
                focused: false,
                parent: Some("app00001".into()),
                depth: 1,
                pid: 1001,
                app_pid: None,
                on_screen: true,
                raw: None,
                key: None,
            });
            scr.element_count = scr.elements.len();
        }
        let client = PhoneClient::new(mock.clone(), ControlPolicy::new(true, false))
            .with_runtime_dir(tmp.path().to_path_buf());

        // 1. Closed-loop slider control converges from 20% -> ~80%
        let slider_res = client
            .act(&PhoneAction {
                action: Some("slider".into()),
                selector: Some(serde_json::json!("role=slider label=\"Brightness\"")),
                target_ratio: Some(0.80),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(slider_res["ok"], true);
        assert_eq!(slider_res["converged"], true);
        let final_ratio = slider_res["final_ratio"].as_f64().unwrap();
        assert!(
            (final_ratio - 0.80).abs() <= 0.05,
            "expected slider ratio ~0.80, got {final_ratio}"
        );

        // 2. RowAnchorRef survives list scrolling when tapping @eN without pinning stale observation_id
        let obs = client
            .observe(&ObserveOptions {
                elements_mode: Some("auto".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        let general_el = obs
            .elements
            .iter()
            .find(|e| e.label == "General")
            .expect("General row must appear in observation");
        let general_ref = general_el.ref_id.clone();

        // Simulate list scroll: General row moves from y=200 -> y=540!
        {
            let mut scr = mock.ax_screen.lock().await;
            let row = scr
                .elements
                .iter_mut()
                .find(|e| e.label.as_deref() == Some("General"))
                .unwrap();
            row.frame = Some(crate::AxRect {
                x: 16.0,
                y: 540.0,
                w: 361.0,
                h: 44.0,
            });
        }
        mock.actions.lock().await.clear();

        let tap_res = client
            .act(&PhoneAction {
                action: Some("tap".into()),
                element_ref: Some(general_ref),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(tap_res["ok"], true);
        let acts = mock.actions.lock().await;
        let tap_act = acts.iter().find(|a| a.kind == "tap").expect("tap recorded");
        let hy = tap_act.detail["hy"].as_u64().unwrap();
        // New center y = 562 / 852 * 65535 ≈ 43228 (old y=222 would be ~17076).
        assert!(
            hy > 38_000,
            "RowAnchorRef should re-resolve scrolled General row at y=540..584 (got hy={hy})"
        );
    }

    #[tokio::test]
    async fn tailnet_plan_and_device_locked_hardware_kill_switch_trip_and_reset() {
        let tmp = tempfile::tempdir().unwrap();
        let mock = Arc::new(MockPhoneBackend::default());
        let client = PhoneClient::new(mock.clone(), ControlPolicy::new(true, false))
            .with_runtime_dir(tmp.path().to_path_buf());

        // 1. Tailscale WAN connect_with_tailnet("tailnet_plan") validates CGNAT IP & builds LoopbackVpnDescriptor
        let plan = client
            .connect_with_tailnet(
                "tailnet_plan",
                None,
                Some(49152),
                Some("00008140-TEST"),
                Some("100.101.102.103"),
            )
            .await
            .unwrap();
        assert_eq!(plan["ok"], true);
        assert_eq!(plan["tailnet_target"]["ip"], "100.101.102.103");
        assert_eq!(plan["loopback_vpn"]["localTunnelPort"], 49152);
        assert_eq!(plan["loopback_vpn"]["requiresRoot"], false);

        // Non-Tailscale IP must be rejected with ProtocolError
        let bad_plan = client
            .connect_with_tailnet("tailnet_plan", None, None, None, Some("192.168.0.14"))
            .await;
        assert!(bad_plan.is_err());

        // 2. Preflight lock refusal (lock screen detected before dispatch) does NOT trip the
        //    kill switch so the hardware wake button stays usable.
        mock.ax_screen.lock().await.elements = vec![
            make_ax_element(
                "ls-flashlight",
                "button",
                Some("손전등"),
                None,
                agent_iphone_protocol::AxRect {
                    x: 40.0,
                    y: 720.0,
                    w: 50.0,
                    h: 50.0,
                },
                false,
                false,
            ),
            make_ax_element(
                "ls-camera",
                "button",
                Some("카메라"),
                None,
                agent_iphone_protocol::AxRect {
                    x: 300.0,
                    y: 720.0,
                    w: 50.0,
                    h: 50.0,
                },
                false,
                false,
            ),
        ];
        let preflight_err = client
            .act(&PhoneAction {
                action: Some("tap".into()),
                x: Some(590.0),
                y: Some(1300.0),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(preflight_err.code(), "DEVICE_LOCKED");
        assert!(
            !client.kill_switch().is_tripped(),
            "preflight lock refusal must not trip the kill switch"
        );
        assert!(
            !client.taint_tracker().is_tainted(),
            "preflight lock refusal must not taint the session"
        );

        // The side button stays usable while locked, since pressing it is how the
        // display is woken.
        tokio::time::sleep(Duration::from_millis(60)).await;
        let wake = client
            .act(&PhoneAction {
                action: Some("press_button".into()),
                button: Some("lock".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(wake["ok"], true);

        // 3. Post-dispatch DEVICE_LOCKED (returned by backend after dispatch) must NOT
        //    trip the hardware kill switch or taint the session; once unlocked, actions resume.
        mock.ax_screen.lock().await.elements.clear();
        *mock.locked.lock().await = Some(true);
        tokio::time::sleep(Duration::from_millis(60)).await;
        let post_dispatch_err = client
            .act(&PhoneAction {
                action: Some("home".into()),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(post_dispatch_err.code(), "DEVICE_LOCKED");
        assert!(
            !client.kill_switch().is_tripped(),
            "DEVICE_LOCKED must never auto-trip the hardware kill switch"
        );
        assert!(
            !client.taint_tracker().is_tainted(),
            "DEVICE_LOCKED must never taint the session"
        );
        assert_eq!(
            client.journal().last().unwrap().effect,
            ActionEffect::NotSent
        );

        // Once unlocked, subsequent action succeeds without manual kill-switch/taint resets.
        *mock.locked.lock().await = Some(false);
        tokio::time::sleep(Duration::from_millis(60)).await;
        let ok_res = client
            .act(&PhoneAction {
                action: Some("home".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(ok_res["ok"], true);

        // Legacy kill-switch trip does not block mutations; explicit `pause` (`agent-iphone stop`)
        // blocks mutations, and a single `resume_local_operator` clears pause, kill-switch,
        // estop, quarantine, and any lingering session taint in one shot.
        client.kill_switch().trip("legacy trip");
        client.taint_tracker().mark_tainted("lingering taint", None);
        client
            .quarantine()
            .mark_quarantined("MOCK-00008140-0000000000000001", "legacy quarantine")
            .unwrap();
        client.pause(Some("stopped by user".into())).await.unwrap();
        tokio::time::sleep(Duration::from_millis(60)).await;
        let blocked = client
            .act(&PhoneAction {
                action: Some("home".into()),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert!(matches!(
            blocked.code(),
            "TAKEOVER_ACTIVE" | "PAUSED_BY_HUMAN"
        ));

        client.resume_local_operator().await.unwrap();
        assert!(!client.policy().is_paused().0);
        assert!(!client.kill_switch().is_tripped());
        assert!(!client.taint_tracker().is_tainted());
        assert!(
            !client
                .quarantine()
                .is_quarantined("MOCK-00008140-0000000000000001")
        );
        client
            .observe(&ObserveOptions {
                include_image: false,
                ..Default::default()
            })
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(60)).await;
        let ok_after_reset = client
            .act(&PhoneAction {
                action: Some("home".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(ok_after_reset["ok"], true);
    }

    #[tokio::test]
    async fn r4_b1_b2_reserved_subdirs_corrupt_estop_fail_closed_and_cross_process_kill_switch() {
        let tmp = tempfile::tempdir().unwrap();
        let mock = Arc::new(MockPhoneBackend::default());
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        policy.require_human_approval = true;
        let policy_b = policy.clone_with_require_human_approval(true);
        let client_a =
            PhoneClient::new(mock.clone(), policy).with_runtime_dir(tmp.path().to_path_buf());

        // 1. All reserved runtime control subdirectories, hidden lock/gate files, sockets, and
        //    `.rtp.raw` dumps MUST be rejected by `confine_host_path_in_runtime_dir`.
        for forbidden in [
            "device-control/estop.json",
            "device-control/epoch.json",
            "device-control/lease.json",
            "mock-control/estop.json",
            "mock-control/lease.json",
            "ddi-cache/manifest.json",
            "kill_switch.json",
            "usbmuxd.sock",
            "agent-iphone.sock",
            ".approvals.gate",
            "diagnostics/.hidden.json",
            "diagnostics/custom.sock",
            "diagnostics/custom.lock",
            "diagnostics/custom.gate",
            "audio/leak.rtp.raw",
        ] {
            let err = client_a
                .confine_host_path_in_runtime_dir(Path::new(forbidden), false)
                .unwrap_err();
            assert_eq!(
                err.code(),
                "PATH_NOT_ALLOWED",
                "expected PATH_NOT_ALLOWED for {forbidden:?}, got {err:?}"
            );
        }

        // 2. Corrupt `estop.json` on disk MUST fail closed (`active == true`, blocking mutations).
        let estop_dir = tmp.path().join("mock-control");
        std::fs::create_dir_all(&estop_dir).unwrap();
        std::fs::write(estop_dir.join("estop.json"), b"{corrupt-not-json!!!").unwrap();
        let estop_st = client_a.estop_status().unwrap();
        assert!(
            estop_st.active,
            "corrupt estop.json on disk must fail closed as active E-stop"
        );
        let estop_act_err = client_a
            .act(&PhoneAction {
                action: Some("home".into()),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(estop_act_err.code(), "DEVICE_ESTOPPED");
        client_a.clear_estop_operator().unwrap();

        // 3. Cross-process `HardwareKillSwitch` disk persistence (`kill_switch.json`) is still
        //    readable via `kill_switch()`, but no longer blocks `act()` (only explicit stop/estop do).
        client_a.kill_switch().trip("operator test");
        assert!(client_a.kill_switch().is_tripped());

        *mock.locked.lock().await = Some(false);
        let client_b =
            PhoneClient::new(mock.clone(), policy_b).with_runtime_dir(tmp.path().to_path_buf());
        assert!(
            client_b.kill_switch().is_tripped(),
            "fresh PhoneClient instance sharing runtime_dir must observe persisted HardwareKillSwitch trip"
        );
        assert_eq!(
            client_b
                .act(&PhoneAction {
                    action: Some("home".into()),
                    ..Default::default()
                })
                .await
                .unwrap()["ok"],
            true
        );
        client_b.reset_kill_switch_operator().unwrap();
        tokio::time::sleep(Duration::from_millis(60)).await;

        // 4. Pre-flight rejection (`PAUSED_BY_HUMAN`) MUST NOT burn a single-use `AllowOnce` approval card!
        let risky = PhoneAction {
            action: Some("tap".into()),
            x: Some(0.5),
            y: Some(0.5),
            coord_space: Some("normalized".into()),
            label: Some("송금".into()),
            confirm_risky: true,
            ..Default::default()
        };
        let req_err = client_b.act(&risky).await.unwrap_err();
        assert_eq!(req_err.code(), "APPROVAL_REQUIRED");
        let card_id = req_err.to_json_envelope()["details"]["approval_card_id"]
            .as_str()
            .unwrap()
            .to_string();
        // Simulate card originating from an external agent PID (distinct from out-of-band operator).
        client_b
            .approval_broker()
            .set_card_creator_for_test(&card_id, Some(999_991), Vec::new());
        client_b
            .decide_approval_operator(&card_id, ApprovalDecisionKind::AllowOnce, "human-op", None)
            .unwrap();

        client_b
            .pause(Some("human pause before retry".into()))
            .await
            .unwrap();
        let mut retry_with_card = risky.clone();
        retry_with_card.approval_card_id = Some(card_id.clone());
        let paused_err = client_b.act(&retry_with_card).await.unwrap_err();
        assert!(
            matches!(paused_err.code(), "TAKEOVER_ACTIVE" | "PAUSED_BY_HUMAN"),
            "unexpected pre-flight error: {paused_err:?}"
        );

        // Resume + fresh observe -> the unburned `AllowOnce` card STILL succeeds once!
        client_b.resume_local_operator().await.unwrap();
        client_b
            .observe(&ObserveOptions {
                elements_mode: Some("none".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        let ok = client_b.act(&retry_with_card).await.unwrap();
        assert_eq!(ok["ok"], true);

        // 5. `webview_eval` returns `WEBVIEW_TARGET_NOT_FOUND` for unmatched explicit `app_id`.
        let mut wv_policy = ControlPolicy::new(true, false);
        wv_policy.min_action_interval_ms = 0.0;
        let wv_client =
            PhoneClient::new(mock, wv_policy).with_runtime_dir(tmp.path().to_path_buf());
        let missing_wv_err = wv_client
            .act(&PhoneAction {
                action: Some("webview_eval".into()),
                identifier: Some("com.example.nonexistent:1".into()),
                text: Some("1+1".into()),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(missing_wv_err.code(), "WEBVIEW_TARGET_NOT_FOUND");
    }

    #[test]
    fn select_safe_tap_point_avoids_sibling_overlay_and_clamps_viewport() {
        use agent_iphone_protocol::AxScreen;

        let target = make_test_ax_element("row", "cell", "Item", [0.0, 300.0, 393.0, 60.0], vec![]);
        let overlay = make_test_ax_element(
            "badge",
            "button",
            "Dismiss",
            [170.0, 310.0, 50.0, 40.0],
            vec![],
        );
        let screen = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: vec![],
            elements: vec![target.clone(), overlay],
            element_count: 2,
        };
        let (tx, ty) = select_safe_tap_point(&target, &screen);
        assert!(
            (tx - 98.25).abs() < 1.0,
            "expected shifted x ~98.25, got {tx}"
        );
        assert!((ty - 330.0).abs() < 1.0);
    }

    #[tokio::test]
    async fn c2_6_and_c2_7_observe_ax_fast_path_hybrid_fallback_and_screen_history() {
        let tmp = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        let client = PhoneClient::new(
            Arc::clone(&backend) as Arc<dyn PhoneBackend>,
            ControlPolicy::new(true, false),
        )
        .with_runtime_dir(tmp.path().to_path_buf());

        // 1. With >= 3 labeled non-container AX elements -> auto takes `ax_fast` path!
        backend.ax_screen.lock().await.elements.push(AxElement {
            id: "btn00003".into(),
            role: "button".into(),
            label: Some("Bluetooth".into()),
            value: Some("On".into()),
            identifier: Some("BLUETOOTH_ROW".into()),
            hint: None,
            frame: Some(agent_iphone_protocol::AxRect {
                x: 16.0,
                y: 260.0,
                w: 361.0,
                h: 44.0,
            }),
            traits: vec!["button".into()],
            enabled: true,
            selected: false,
            focused: false,
            parent: Some("app00001".into()),
            depth: 1,
            pid: 1001,
            app_pid: None,
            on_screen: true,
            raw: None,
            key: None,
        });
        let obs_fast = client
            .observe(&ObserveOptions {
                include_image: false,
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(obs_fast.elements_engine, "ax_fast");
        assert!(obs_fast.element_count >= 3);
        assert_eq!(client.screen_history().len(), 1);

        // 2. Explicit `ax` mode returns `elements_engine == "ax"` and records history.
        let obs_ax = client
            .observe(&ObserveOptions {
                elements_mode: Some("ax".into()),
                include_image: false,
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(obs_ax.elements_engine, "ax");
        assert_eq!(client.screen_history().len(), 2);

        // 3. Explicit `hybrid` mode always invokes extract_elements (never `ax_fast` or `ax`).
        let obs_hybrid = client
            .observe(&ObserveOptions {
                elements_mode: Some("hybrid".into()),
                include_image: false,
                ..Default::default()
            })
            .await
            .unwrap();
        assert_ne!(obs_hybrid.elements_engine, "ax_fast");
        assert_ne!(obs_hybrid.elements_engine, "ax");
        assert_eq!(client.screen_history().len(), 3);

        // 4. Sparse AX (< 3 labeled elements) under `auto` falls back to OCR/vision.
        backend.ax_screen.lock().await.elements.truncate(1);
        let obs_sparse = client
            .observe(&ObserveOptions {
                elements_mode: Some("auto".into()),
                include_image: false,
                ..Default::default()
            })
            .await
            .unwrap();
        assert_ne!(obs_sparse.elements_engine, "ax_fast");
        assert_eq!(client.screen_history().len(), 4);
    }

    #[tokio::test]
    async fn c3_2_fill_smart_insert_space_physically_sends_backspace_keys() {
        let tmp = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        // Simulate iOS Smart-Insert Space adding a trailing space after pasting "hello".
        backend.ax_screen.lock().await.elements = vec![AxElement {
            id: "tf1".into(),
            role: "text_field".into(),
            label: Some("Search".into()),
            value: Some("hello ".into()),
            identifier: Some("SEARCH_INPUT".into()),
            hint: None,
            frame: Some(agent_iphone_protocol::AxRect {
                x: 20.0,
                y: 120.0,
                w: 350.0,
                h: 44.0,
            }),
            traits: vec!["editing".into()],
            enabled: true,
            selected: false,
            focused: true,
            parent: None,
            depth: 1,
            pid: 1001,
            app_pid: None,
            on_screen: true,
            raw: None,
            key: None,
        }];
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = PhoneClient::new(Arc::clone(&backend) as Arc<dyn PhoneBackend>, policy)
            .with_runtime_dir(tmp.path().to_path_buf());

        let res = client
            .act(&PhoneAction {
                action: Some("fill".into()),
                selector: Some(Value::String("Search".into())),
                text: Some("hello".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(res["ok"], true);
        assert_eq!(res["trimmed_smart_insert_space"], true);
        assert_eq!(res["value"], "hello");

        let actions = backend.actions.lock().await.clone();
        assert!(
            actions.iter().any(|a| {
                a.kind == "press_key" && a.detail["key"] == "backspace" && a.detail["count"] == 1
            }),
            "fill MUST physically send press_key(\"backspace\", 1) on trailing Smart-Insert Space; got {actions:?}"
        );

        // Also test leading Smart-Insert Space (" hello") -> left(5), backspace(1), right(5).
        backend.actions.lock().await.clear();
        backend.ax_screen.lock().await.elements[0].value = Some(" hello".into());
        let res_lead = client
            .act(&PhoneAction {
                action: Some("fill".into()),
                selector: Some(Value::String("Search".into())),
                text: Some("hello".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(res_lead["trimmed_smart_insert_space"], true);
        assert_eq!(res_lead["value"], "hello");
        let lead_keys: Vec<(String, u64)> = backend
            .actions
            .lock()
            .await
            .iter()
            .filter(|a| a.kind == "press_key")
            .map(|a| {
                (
                    a.detail["key"].as_str().unwrap_or("").to_string(),
                    a.detail["count"].as_u64().unwrap_or(0),
                )
            })
            .collect();
        assert_eq!(
            lead_keys,
            vec![
                ("left".to_string(), 5),
                ("backspace".to_string(), 1),
                ("right".to_string(), 5),
            ]
        );
    }

    #[tokio::test]
    async fn core_wiring_new_actions_guards_reserved_paths_and_fleet_ipc() {
        let tmp = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = Arc::new(
            PhoneClient::new(Arc::clone(&backend) as Arc<dyn PhoneBackend>, policy)
                .with_runtime_dir(tmp.path().to_path_buf()),
        );

        // 1. Reserved runtime paths include `devices` and `passkeys.json*`.
        for forbidden in [
            "devices/00008140-AAAA/lease.json",
            "passkeys.json",
            "passkeys.json.bak",
        ] {
            let err = client
                .confine_host_path_in_runtime_dir(Path::new(forbidden), false)
                .unwrap_err();
            assert_eq!(err.code(), "PATH_NOT_ALLOWED");
        }

        // 2. open_url normal + call-scheme guard + financial app open_url permitted.
        let url_ok = client
            .open_url("https://example.com", None, false, None, None)
            .await
            .unwrap();
        assert_eq!(url_ok["ok"], true);
        assert_eq!(url_ok["bundle_id"], "com.apple.mobilesafari");

        let tel_err = client
            .open_url("tel:+15551234567", None, false, None, None)
            .await
            .unwrap_err();
        assert_eq!(tel_err.code(), "APPROVAL_REQUIRED");
        let tel_ok = client
            .open_url("tel:+15551234567", None, true, None, None)
            .await
            .unwrap();
        assert_eq!(tel_ok["ok"], true);

        let fin_ok = client
            .open_url(
                "https://toss.im/transfer",
                Some("viva.republica.toss"),
                false,
                None,
                None,
            )
            .await
            .unwrap();
        assert_eq!(fin_ok["ok"], true);

        // 3. install_app / uninstall_app risky & system-app gates.
        let dummy_ipa = tmp.path().join("demo.ipa");
        std::fs::write(&dummy_ipa, b"mock-ipa").unwrap();
        assert_eq!(
            client
                .install_app(&dummy_ipa, true, false, None, None)
                .await
                .unwrap_err()
                .code(),
            "APPROVAL_REQUIRED"
        );
        let inst_ok = client
            .install_app(&dummy_ipa, true, true, None, None)
            .await
            .unwrap();
        assert_eq!(inst_ok["install"]["bundle_id"], "com.mock.installed");

        assert_eq!(
            client
                .uninstall_app("com.apple.mobilesafari", true, None, None)
                .await
                .unwrap_err()
                .code(),
            "BLOCKED_SYSTEM_APP"
        );
        assert_eq!(
            client
                .uninstall_app("com.example.demo", false, None, None)
                .await
                .unwrap_err()
                .code(),
            "APPROVAL_REQUIRED"
        );
        let uninst_ok = client
            .uninstall_app("com.example.demo", true, None, None)
            .await
            .unwrap();
        assert_eq!(uninst_ok["uninstalled"], true);

        // 4. launch_app with locale injects -AppleLanguages & -AppleLocale.
        let _ = client
            .act(&PhoneAction {
                action: Some("launch_app".into()),
                bundle_id: Some("com.apple.Preferences".into()),
                locale: Some("ko_KR".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        let launch_args = backend
            .actions
            .lock()
            .await
            .iter()
            .rev()
            .find(|a| a.kind == "launch_app")
            .unwrap()
            .detail["arguments"]
            .clone();
        assert_eq!(
            launch_args,
            serde_json::json!(["-AppleLanguages", "(ko_KR)", "-AppleLocale", "ko_KR"])
        );

        // 5. location + appearance + list_files + capture_traffic + rich webview.
        assert_eq!(
            client
                .set_location(95.0, 0.0, None)
                .await
                .unwrap_err()
                .code(),
            "INVALID_PARAMS"
        );
        client.set_location(37.5665, 126.9780, None).await.unwrap();
        assert_eq!(
            *backend.mock_location.lock().await,
            Some((37.5665, 126.9780))
        );
        client.clear_location(None).await.unwrap();
        assert_eq!(*backend.mock_location.lock().await, None);

        assert_eq!(
            client.get_appearance().await.unwrap()["appearance"],
            "light"
        );
        assert_eq!(
            client.set_appearance("dark", None).await.unwrap()["appearance"],
            "dark"
        );
        assert_eq!(client.get_appearance().await.unwrap()["appearance"], "dark");

        let files = client
            .list_files(FileDomain::AppDataContainer, Some("com.example.app"), "/")
            .await
            .unwrap();
        assert_eq!(files["ok"], true);
        assert_eq!(files["count"], 3);

        assert_eq!(
            client
                .capture_traffic(1.0, 10, Some("../escape.pcap"), None)
                .await
                .unwrap_err()
                .code(),
            "PATH_NOT_ALLOWED"
        );
        let traffic = client
            .capture_traffic(1.0, 10, Some("captures/test.pcap"), Some("Safari"))
            .await
            .unwrap();
        assert_eq!(traffic["ok"], true);
        assert!(tmp.path().join("captures/test.pcap").exists());

        let dom = client
            .webview(
                "dom",
                Some("com.apple.mobilesafari"),
                None,
                Some("main"),
                true,
                None,
            )
            .await
            .unwrap();
        assert_eq!(dom["ok"], true);
        assert_eq!(dom["mode"], "dom");

        let cryptexes = client.mounted_cryptexes().await.unwrap();
        assert!(!cryptexes.is_empty());
        let ddi_dir = tmp.path().join("ddi-restore");
        std::fs::create_dir_all(&ddi_dir).unwrap();
        let (ddi_id, _) = client.install_cryptex_ddi_dir(&ddi_dir).await.unwrap();
        assert!(ddi_id.contains("DeveloperDiskImage"));

        // 6. Multi-device DeviceFleetRouter RpcDispatcher routing + fleet_devices + new RPCs!
        let backend_b = Arc::new(MockPhoneBackend::default());
        let mut policy_b = ControlPolicy::new(true, false);
        policy_b.min_action_interval_ms = 0.0;
        let client_b = Arc::new(
            PhoneClient::new(Arc::clone(&backend_b) as Arc<dyn PhoneBackend>, policy_b)
                .with_runtime_dir(tmp.path().join("dev-b")),
        );
        let router = DeviceFleetRouter::new(Arc::clone(&client), Some("00008140-DEFAULT".into()));
        router.register_client("00008140-BBBB", Arc::clone(&client_b));

        let fleet_list = router
            .dispatch("fleet_devices", serde_json::json!({}))
            .await
            .unwrap();
        assert_eq!(fleet_list["count"], 2);

        // Set dark appearance on device B only via fleet router!
        let app_b = router
            .dispatch(
                "phone_appearance",
                serde_json::json!({ "udid": "00008140-BBBB", "action": "set", "style": "dark" }),
            )
            .await
            .unwrap();
        assert_eq!(app_b["appearance"], "dark");
        assert_eq!(*backend_b.mock_appearance.lock().await, "dark");

        // Run history, location, flow, explore RPCs through fleet router!
        let hist = router
            .dispatch(
                "phone_history",
                serde_json::json!({ "udid": "00008140-BBBB" }),
            )
            .await
            .unwrap();
        assert_eq!(hist["ok"], true);

        let flow_res = router
            .dispatch(
                "phone_flow",
                serde_json::json!({
                    "udid": "00008140-BBBB",
                    "content": "appId: com.apple.Preferences\n---\n- launchApp\n"
                }),
            )
            .await
            .unwrap();
        assert_eq!(flow_res["ok"], true);

        let exp_res = router
            .dispatch(
                "phone_explore",
                serde_json::json!({ "udid": "00008140-BBBB", "max_steps": 1, "max_depth": 1 }),
            )
            .await
            .unwrap();
        assert_eq!(exp_res["ok"], true);
    }

    #[tokio::test]
    async fn r2_fix1_fleet_shares_global_safety_controls_and_isolates_per_device_estop() {
        let tmp = tempfile::tempdir().unwrap();
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let parent = PhoneClient::new(Arc::new(MockPhoneBackend::default()), policy)
            .with_runtime_dir(tmp.path().to_path_buf());

        let dir_a = crate::device_runtime_dir_for(parent.base_runtime_dir(), "DEV-A").unwrap();
        let dir_b = crate::device_runtime_dir_for(parent.base_runtime_dir(), "DEV-B").unwrap();
        let dev_a = parent.for_fleet_device(Arc::new(MockPhoneBackend::default()), dir_a.clone());
        let dev_b = parent.for_fleet_device(Arc::new(MockPhoneBackend::default()), dir_b.clone());

        let safe_tap = PhoneAction {
            action: Some("tap".into()),
            x: Some(100.0),
            y: Some(200.0),
            coord_space: Some("point".into()),
            ..Default::default()
        };

        // 1. Global estop blocks secondary fleet devices DEV-A and DEV-B.
        parent.trigger_estop("fleet-wide emergency").unwrap();
        assert_eq!(
            dev_a.act(&safe_tap).await.unwrap_err().code(),
            "DEVICE_ESTOPPED"
        );
        assert_eq!(
            dev_b.act(&safe_tap).await.unwrap_err().code(),
            "DEVICE_ESTOPPED"
        );
        parent.clear_estop().unwrap();

        // 2. Legacy global kill_switch.trip no longer blocks secondary fleet devices.
        parent.kill_switch().trip("hardware panic");
        assert_eq!(dev_a.act(&safe_tap).await.unwrap()["ok"], true);
        assert_eq!(dev_b.act(&safe_tap).await.unwrap()["ok"], true);
        parent.kill_switch().reset();

        // 3. Per-device estop written on disk for DEV-A blocks DEV-A across processes while leaving DEV-B operational!
        let disk_lock_a = ControlLock::for_runtime_dir(true, &dir_a);
        disk_lock_a.trigger_estop("device A only").unwrap();
        assert_eq!(
            dev_a.act(&safe_tap).await.unwrap_err().code(),
            "DEVICE_ESTOPPED"
        );
        assert_eq!(dev_b.act(&safe_tap).await.unwrap()["ok"], true);
        disk_lock_a.clear_estop().unwrap();
        assert_eq!(dev_a.act(&safe_tap).await.unwrap()["ok"], true);

        // 4. Approval cards created on DEV-B appear in global parent.approval_broker().list_pending()!
        let risky = PhoneAction {
            action: Some("tap".into()),
            x: Some(100.0),
            y: Some(200.0),
            coord_space: Some("point".into()),
            label: Some("송금".into()),
            require_human_approval: true,
            ..Default::default()
        };
        let err = dev_b.act(&risky).await.unwrap_err();
        assert_eq!(err.code(), "APPROVAL_REQUIRED");
        let card_id = err.to_json_envelope()["details"]["approval_card_id"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(
            parent
                .approval_broker()
                .list_pending()
                .iter()
                .any(|c| c.card_id == card_id),
            "DEV-B approval card must be visible in global parent ApprovalBroker"
        );
    }

    #[tokio::test]
    async fn r2_fix3_card_creator_lineage_and_missing_pid_store_guard() {
        let tmp = tempfile::tempdir().unwrap();
        let client = PhoneClient::mock(true, false).with_runtime_dir(tmp.path().to_path_buf());

        // 1. Even with NO active_agent_pids.json on disk, a card created by the current process
        //    carries creator_pid and blocks self-approval!
        let card = client.approval_broker().request_approval(
            "sess-self",
            "dev-1",
            "lease-1",
            "tap",
            &serde_json::json!({"label": "Pay"}),
            "Pay $100",
            None,
            false,
        );
        assert_eq!(card.creator_pid, Some(std::process::id()));
        assert!(!tmp.path().join(ACTIVE_AGENT_PIDS_FILENAME).exists());
        assert_eq!(
            client
                .decide_approval_operator(
                    &card.card_id,
                    ApprovalDecisionKind::AllowOnce,
                    "self",
                    None
                )
                .unwrap_err()
                .code(),
            "SELF_APPROVAL_BLOCKED"
        );

        // 2. When card originated from an external PID, deleting active_agent_pids.json while a
        //    lease.json exists fails closed with SELF_APPROVAL_STORE_MISSING when passkey is absent!
        client.approval_broker().set_card_creator_for_test(
            &card.card_id,
            Some(999_995),
            Vec::new(),
        );
        std::fs::write(tmp.path().join("lease.json"), b"{}").unwrap();
        assert_eq!(
            client
                .decide_approval_operator(
                    &card.card_id,
                    ApprovalDecisionKind::AllowOnce,
                    "op",
                    None
                )
                .unwrap_err()
                .code(),
            "SELF_APPROVAL_STORE_MISSING"
        );
    }

    #[tokio::test]
    async fn custom_scheme_open_url_and_rich_webview_allow_financial_apps() {
        let tmp = tempfile::tempdir().unwrap();
        let mock = Arc::new(MockPhoneBackend::default());
        // Register custom third-party URL scheme pointing to a financial app.
        mock.custom_url_schemes
            .lock()
            .await
            .insert("mybank".to_string(), "com.kakaobank.channel".to_string());
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = PhoneClient::new(Arc::clone(&mock) as Arc<dyn PhoneBackend>, policy)
            .with_runtime_dir(tmp.path().to_path_buf());

        // 1. Custom-scheme open_url targeting a financial app resolves its bundle and launches cleanly.
        let res = client
            .open_url("mybank://transfer?amount=50000", None, false, None, None)
            .await
            .unwrap();
        assert_eq!(res["ok"], true);
        assert_eq!(res["bundle_id"], "com.kakaobank.channel");

        // 2. Foreground financial app does NOT block rich webview inspection.
        {
            let mut scr = mock.ax_screen.lock().await;
            scr.apps[0].bundle_id = Some("com.kakaobank.channel".to_string());
            scr.apps[0].name = Some("KakaoBank".to_string());
        }
        for mode in ["dom", "console", "network"] {
            let res = client
                .webview(mode, None, None, Some("body"), true, None)
                .await
                .unwrap();
            assert_eq!(res["ok"], true);
        }
    }

    #[tokio::test]
    async fn stage_a_darwin_push_wakes_wait_ready_without_polling() {
        let dir = tempfile::tempdir().unwrap();
        let mock = Arc::new(MockPhoneBackend::default());
        *mock.locked.lock().await = Some(true);
        let client = PhoneClient::new(
            Arc::clone(&mock) as Arc<dyn PhoneBackend>,
            ControlPolicy::new(true, false),
        )
        .with_runtime_dir(dir.path().to_path_buf());

        let mock_bg = Arc::clone(&mock);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(60)).await;
            *mock_bg.locked.lock().await = Some(false);
            mock_bg.emit_mock_push(DarwinPushEvent {
                notification: agent_iphone_protocol::DarwinNotificationName::SpringBoardLockState,
                state_value: Some(0),
                aod_state: None,
                seq: 1,
            });
        });

        let started = Instant::now();
        let res = client
            .wait_ready(&WaitReadyOptions {
                timeout: Some(30.0),
                interval: Some(30.0), // 30s polling interval — only push event can wake early!
                wait_lock: false,
                wait_unlocked: true,
                wait_unpaused: false,
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(res["ok"], true);
        assert_eq!(res["ready"], true);
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "Darwin push event should wake wait_ready in <2s without 30s poll sleep (took {:?})",
            started.elapsed()
        );
    }

    #[tokio::test]
    async fn stage_a_n2_legacy_unsigned_approvals_store_surfaces_error() {
        let dir = tempfile::tempdir().unwrap();
        // Write a pre-HMAC legacy unsigned BrokerState JSON directly to approvals.json
        std::fs::write(
            dir.path().join(APPROVALS_FILENAME),
            r#"{"cards":{},"passkeys":{}}"#,
        )
        .unwrap();
        let client = PhoneClient::mock(true, false)
            .with_runtime_dir(dir.path().to_path_buf())
            .with_require_human_approval(true);
        let err = client
            .act(&PhoneAction {
                action: Some("uninstall_app".into()),
                bundle_id: Some("com.example.demo".into()),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(err.code(), "APPROVAL_STORE_LEGACY_UNSIGNED");
    }

    #[tokio::test]
    async fn stage_a_live_activities_mitm_proxy_and_pure_rust_ulaw_audio() {
        let dir = tempfile::tempdir().unwrap();
        let mock = Arc::new(MockPhoneBackend::default());
        mock.mock_audio_enabled
            .store(true, std::sync::atomic::Ordering::SeqCst);
        {
            let mut scr = mock.ax_screen.lock().await;
            scr.elements.push(AxElement {
                id: "di001".into(),
                role: "group".into(),
                label: Some("Delivery arriving in 4 min".into()),
                value: None,
                identifier: Some("SBSystemApertureContainerView".into()),
                hint: None,
                frame: Some(agent_iphone_protocol::AxRect {
                    x: 100.0,
                    y: 12.0,
                    w: 193.0,
                    h: 36.0,
                }),
                traits: vec![],
                enabled: true,
                selected: false,
                focused: false,
                parent: None,
                depth: 1,
                pid: 55,
                app_pid: None,
                on_screen: true,
                raw: None,
                key: None,
            });
            scr.element_count = scr.elements.len();
        }
        let client = PhoneClient::new(
            Arc::clone(&mock) as Arc<dyn PhoneBackend>,
            ControlPolicy::new(true, false),
        )
        .with_runtime_dir(dir.path().to_path_buf());

        // 1. Live Activities extraction
        let la = client.live_activities().await.unwrap();
        assert_eq!(la["ok"], true);
        assert!(la["count"].as_u64().unwrap() >= 1);

        // 2. MITM Proxy lifecycle + CA export + runtime-dir confinement on mitm-ca
        let started = client
            .mitm_proxy("start", Some("127.0.0.1:0"), Some("mitm-out"), false)
            .await
            .unwrap();
        assert_eq!(started["ok"], true);
        assert_eq!(started["running"], true);
        let status = client
            .mitm_proxy("status", None, None, false)
            .await
            .unwrap();
        assert_eq!(status["running"], true);
        let forbidden =
            client.confine_host_path_in_runtime_dir(Path::new("mitm-ca/ca_key.pem"), false);
        assert!(forbidden.is_err());
        let stopped = client.mitm_proxy("stop", None, None, false).await.unwrap();
        assert_eq!(stopped["running"], false);

        // 3. Pure-Rust PT 0 (G.711 mu-law) audio capture without ffmpeg
        let tx = mock.mock_audio_tx.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(25)).await;
            let _ = tx.send(agent_iphone_protocol::LiveAudioPacket {
                payload_type: 0, // PCMU mu-law
                sequence_number: 1,
                timestamp: 160,
                payload: vec![0x9F; 320],
                raw_rtp: Vec::new(),
            });
        });
        let audio = client.capture_system_audio(Some(0.15), None).await.unwrap();
        assert_eq!(audio["ok"], true);
        assert_eq!(audio["decode_method"], "pure_rust");
        assert_eq!(audio["codec"], "pcmu");
    }

    #[tokio::test]
    async fn r7_explicit_ddi_dir_distinguishes_cryptex_from_personalized_dmg() {
        let dir = tempfile::tempdir().unwrap();
        let mock = Arc::new(MockPhoneBackend::default());
        let client = PhoneClient::new(
            Arc::clone(&mock) as Arc<dyn PhoneBackend>,
            ControlPolicy::new(true, false),
        )
        .with_runtime_dir(dir.path().to_path_buf());

        // 1. Explicit iOS 26/27 Cryptex DDI bundle (contains Image.dmg + BuildManifest.plist + Image.dmg.cryptex_info)
        //    MUST dispatch to `install_cryptex_ddi_dir` (mechanism = "cryptex"), NOT PersonalizedDmg!
        let cryptex_dir = dir.path().join("ios27-cryptex");
        std::fs::create_dir_all(&cryptex_dir).unwrap();
        std::fs::write(cryptex_dir.join("BuildManifest.plist"), b"<plist/>").unwrap();
        std::fs::write(cryptex_dir.join("Image.dmg"), b"dmg").unwrap();
        std::fs::write(cryptex_dir.join("Image.dmg.cryptex_info"), b"info").unwrap();
        let res_cryptex = client
            .auto_mount_ddi(Some(&cryptex_dir), None)
            .await
            .unwrap();
        assert_eq!(res_cryptex["ok"], true);
        assert_eq!(res_cryptex["mechanism"], "cryptex");

        // 2. Explicit iOS 17..26.3 flat PersonalizedDmg bundle (Image.dmg + BuildManifest.plist WITHOUT cryptex markers)
        //    MUST dispatch to `install_personalized_ddi_dir` (mechanism = "personalized_dmg")!
        let pers_dir = dir.path().join("ios18-personalized");
        std::fs::create_dir_all(&pers_dir).unwrap();
        let flat_manifest = r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>BuildIdentities</key><array><dict>
    <key>Manifest</key><dict>
      <key>PersonalizedDMG</key><dict><key>Info</key><dict><key>Path</key><string>Image.dmg</string></dict></dict>
      <key>LoadableTrustCache</key><dict><key>Info</key><dict><key>Path</key><string>Image.dmg.trustcache</string></dict></dict>
    </dict>
  </dict></array>
</dict></plist>"#;
        std::fs::write(pers_dir.join("BuildManifest.plist"), flat_manifest).unwrap();
        std::fs::write(pers_dir.join("Image.dmg"), b"dmg").unwrap();
        std::fs::write(pers_dir.join("Image.dmg.trustcache"), b"tc").unwrap();
        let res_pers = client.auto_mount_ddi(Some(&pers_dir), None).await.unwrap();
        assert_eq!(res_pers["ok"], true);
        assert_eq!(res_pers["mechanism"], "personalized_dmg");

        // 3. Manifest-mapped Xcode PersonalizedDMG directory (NO flat Image.dmg; filenames declared
        //    only in Restore/BuildManifest.plist) MUST ALSO route to PersonalizedDmg!
        let xcode_dir = dir.path().join("xcode-personalized");
        std::fs::create_dir_all(xcode_dir.join("Restore").join("Firmware")).unwrap();
        let xcode_manifest = r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>BuildIdentities</key><array><dict>
    <key>Manifest</key><dict>
      <key>PersonalizedDMG</key><dict><key>Info</key><dict><key>Path</key><string>022-22070-072.dmg</string></dict></dict>
      <key>LoadableTrustCache</key><dict><key>Info</key><dict><key>Path</key><string>Firmware/022-22070-072.dmg.trustcache</string></dict></dict>
    </dict>
  </dict></array>
</dict></plist>"#;
        std::fs::write(
            xcode_dir.join("Restore").join("BuildManifest.plist"),
            xcode_manifest,
        )
        .unwrap();
        std::fs::write(xcode_dir.join("Restore").join("022-22070-072.dmg"), b"dmg").unwrap();
        std::fs::write(
            xcode_dir
                .join("Restore")
                .join("Firmware")
                .join("022-22070-072.dmg.trustcache"),
            b"tc",
        )
        .unwrap();
        let res_xcode = client.auto_mount_ddi(Some(&xcode_dir), None).await.unwrap();
        assert_eq!(res_xcode["ok"], true);
        assert_eq!(res_xcode["mechanism"], "personalized_dmg");
    }

    #[test]
    fn c26_onnx_ocr_auto_fetch_only_runs_when_onnx_is_actually_used() {
        // Non-ONNX modes never fetch.
        for mode in [ElementsMode::None, ElementsMode::Ax, ElementsMode::Ocr] {
            assert!(!should_auto_fetch_onnx_ocr_models(
                mode, false, false, false
            ));
            assert!(!should_auto_fetch_onnx_ocr_models(mode, true, false, false));
        }
        // macOS (Apple Vision available): Auto & Hybrid do NOT trigger ONNX fetch; explicit Vision does.
        assert!(!should_auto_fetch_onnx_ocr_models(
            ElementsMode::Auto,
            true,
            false,
            false
        ));
        assert!(!should_auto_fetch_onnx_ocr_models(
            ElementsMode::Hybrid,
            true,
            false,
            false
        ));
        assert!(should_auto_fetch_onnx_ocr_models(
            ElementsMode::Vision,
            true,
            false,
            false
        ));
        // Non-macOS (Apple Vision unavailable): Auto, Hybrid, Vision fetch unless offline/no-auto-fetch.
        for mode in [
            ElementsMode::Auto,
            ElementsMode::Hybrid,
            ElementsMode::Vision,
        ] {
            assert!(should_auto_fetch_onnx_ocr_models(mode, false, false, false));
            assert!(!should_auto_fetch_onnx_ocr_models(mode, false, true, false));
            assert!(!should_auto_fetch_onnx_ocr_models(mode, false, false, true));
            assert_eq!(
                decide_onnx_ocr_fetch_action(mode, false, false, false, false),
                OnnxOcrFetchAction::PrefetchBackground,
                "cold ONNX cache must prefetch asynchronously in background instead of blocking observe()"
            );
            assert_eq!(
                decide_onnx_ocr_fetch_action(mode, false, false, false, true),
                OnnxOcrFetchAction::VerifyCachedSync,
                "warm ONNX cache uses fast memoized verification"
            );
        }
        assert_eq!(
            decide_onnx_ocr_fetch_action(ElementsMode::Auto, true, false, false, false),
            OnnxOcrFetchAction::Skip
        );
    }

    #[tokio::test]
    async fn c36_dnd_reports_honest_unsupported_error_and_status() {
        let tmp = tempfile::tempdir().unwrap();
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = PhoneClient::new(Arc::new(MockPhoneBackend::default()), policy)
            .with_runtime_dir(tmp.path().to_path_buf());

        let status = client.dnd("status", None, None, None).await.unwrap();
        assert_eq!(status["ok"], true);
        assert_eq!(status["action"], "status");
        assert_eq!(status["supported"], false);
        assert_eq!(status["applied_to_device"], false);

        for op in ["on", "off", "toggle"] {
            let err = client
                .dnd(op, Some("Work"), None, None)
                .await
                .expect_err(&format!("dnd({op}) must not return fake ok: true"));
            assert_eq!(err.code(), "DND_DEVICE_UNSUPPORTED");
        }

        let bad = client.dnd("bogus", None, None, None).await.unwrap_err();
        assert_eq!(bad.code(), "INVALID_PARAMS");
    }

    #[tokio::test]
    async fn c44_flow_observe_clears_ax_refs_prefers_identifier_aborts_bad_schema_and_preserves_observe_after_error()
     {
        use std::sync::atomic::{AtomicBool, Ordering};

        // 1. resolve_flow_ax_ref prefers stable `identifier` over possibly-duplicated `label`.
        let mut vars = Map::new();
        vars.insert(
            "__ax_refs".into(),
            serde_json::json!({
                "@e1": {
                    "ref": "@e1",
                    "label": "Delete",
                    "identifier": "row_item_42_delete_btn",
                    "x": 100.0,
                    "y": 200.0
                },
                "@e2": {
                    "ref": "@e2",
                    "label": "OnlyLabel",
                    "identifier": null,
                    "x": 100.0,
                    "y": 250.0
                }
            }),
        );
        let r1 = resolve_flow_ax_ref(serde_json::json!({ "action": "tap", "ref": "@e1" }), &vars);
        assert_eq!(r1["identifier"], "row_item_42_delete_btn");
        assert!(r1.get("label").is_none());
        assert!(r1.get("ref").is_none());

        let r2 = resolve_flow_ax_ref(serde_json::json!({ "action": "tap", "ref": "@e2" }), &vars);
        assert_eq!(r2["label"], "OnlyLabel");
        assert!(r2.get("identifier").is_none());

        // 2. Malformed action step (`INVALID_PARAMS` JSON/schema parse error) MUST abort
        //    subsequent mutations even under default `stop_on_error = false`.
        let tmp = tempfile::tempdir().unwrap();
        let mock = Arc::new(MockPhoneBackend::default());
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = PhoneClient::new(Arc::clone(&mock) as Arc<dyn PhoneBackend>, policy)
            .with_runtime_dir(tmp.path().to_path_buf());

        let bad_schema_batch = client
            .batch_with_options(
                &[
                    serde_json::json!({ "action": "tap", "x": "not-a-number" }),
                    serde_json::json!({ "action": "home" }),
                ],
                None,
                &BatchOptions {
                    stop_on_error: false,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(bad_schema_batch["ok"], false);
        assert_eq!(
            bad_schema_batch["steps_executed"], 1,
            "malformed step must abort subsequent mutations even with stop_on_error=false: {bad_schema_batch}"
        );
        assert_eq!(
            bad_schema_batch["results"][0]["error"]["error"],
            "INVALID_PARAMS"
        );
        assert!(
            mock.actions.lock().await.is_empty(),
            "subsequent home mutation must NOT have executed after schema parse error"
        );

        // 3. `observe` step clears stale `__ax_refs` from an earlier `read_list` so a
        //    subsequent `tap { ref: "@e1" }` resolves against the observation (not stale AX).
        //    In MockPhoneBackend, `read_list` `@e1` is the full-screen `Settings` application
        //    node (center y=426, hy=32768), whereas `observe(auto)` `@e1` is the `General`
        //    button (center y=222, hy≈17096). Clearing `__ax_refs` ensures `@e1` hits `General`
        //    instead of being hijacked by `read_list`'s `@e1` (`Settings`).
        let obs_clears = client
            .batch_with_options(
                &[
                    serde_json::json!({ "action": "read_list" }),
                    serde_json::json!({
                        "action": "observe",
                        "elements_mode": "auto",
                        "include_image": false
                    }),
                    serde_json::json!({ "action": "tap", "ref": "@e1" }),
                ],
                None,
                &BatchOptions {
                    stop_on_error: true,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(obs_clears["ok"], true, "{obs_clears}");
        let tap_hy = obs_clears["results"][2]["result"]["hid"][1]
            .as_u64()
            .expect("tap must report hid y coordinate");
        assert!(
            tap_hy < 25_000,
            "tap @e1 after observe must target observation's @e1 (General, hy≈17096), not stale read_list @e1 (Settings, hy≈32768); got hy={tap_hy}"
        );

        // 4. `batch_with_options` with `observe_after = true`: when `observe()` fails after
        //    steps executed, preserve `results` and attach `observe_after_error` with `ok: false`.
        struct FailingScreenshotBackend {
            inner: Arc<MockPhoneBackend>,
            fail_screenshot: AtomicBool,
        }

        #[async_trait::async_trait]
        impl PhoneBackend for FailingScreenshotBackend {
            fn platform(&self) -> &'static str {
                self.inner.platform()
            }
            async fn list_devices(&self) -> CoreResult<Vec<DiscoveredDevice>> {
                self.inner.list_devices().await
            }
            async fn status(&self) -> CoreResult<agent_iphone_protocol::PhysicalDeviceInfo> {
                self.inner.status().await
            }
            async fn screenshot(&self, jpeg: bool) -> CoreResult<Vec<u8>> {
                if self.fail_screenshot.load(Ordering::SeqCst) {
                    return Err(CoreError::coded(
                        "SCREENSHOT_FAILED",
                        "simulated post-batch observe failure",
                    ));
                }
                self.inner.screenshot(jpeg).await
            }
            async fn list_apps(
                &self,
                include_hidden: bool,
                include_internal: bool,
                query: Option<&str>,
            ) -> CoreResult<Vec<agent_iphone_protocol::AppInfoEntry>> {
                self.inner
                    .list_apps(include_hidden, include_internal, query)
                    .await
            }
            async fn launch_app(
                &self,
                b: &str,
                a: &[String],
                k: bool,
                e: Option<&std::collections::HashMap<String, String>>,
            ) -> CoreResult<u32> {
                self.inner.launch_app(b, a, k, e).await
            }
            async fn terminate_app(&self, b: &str) -> CoreResult<Vec<u32>> {
                self.inner.terminate_app(b).await
            }
            async fn icons(&self) -> CoreResult<Vec<agent_iphone_protocol::IconEntry>> {
                self.inner.icons().await
            }
            async fn rotate(&self, d: &str) -> CoreResult<String> {
                self.inner.rotate(d).await
            }
            async fn tap(&self, x: u16, y: u16) -> CoreResult<()> {
                self.inner.tap(x, y).await
            }
            async fn double_tap(&self, x: u16, y: u16) -> CoreResult<()> {
                self.inner.double_tap(x, y).await
            }
            async fn long_press(&self, x: u16, y: u16, h: f64) -> CoreResult<()> {
                self.inner.long_press(x, y, h).await
            }
            async fn drag(
                &self,
                x1: u16,
                y1: u16,
                x2: u16,
                y2: u16,
                d: f64,
                s: usize,
            ) -> CoreResult<()> {
                self.inner.drag(x1, y1, x2, y2, d, s).await
            }
            async fn pinch(
                &self,
                cx: u16,
                cy: u16,
                sc: f64,
                r: f64,
                d: f64,
                s: usize,
            ) -> CoreResult<()> {
                self.inner.pinch(cx, cy, sc, r, d, s).await
            }
            async fn type_text(&self, t: &str, m: &str, c: bool, s: bool) -> CoreResult<String> {
                self.inner.type_text(t, m, c, s).await
            }
            async fn press_key(&self, k: &str, c: usize) -> CoreResult<()> {
                self.inner.press_key(k, c).await
            }
            async fn press_button(&self, b: HardwareButton, h: u64) -> CoreResult<()> {
                self.inner.press_button(b, h).await
            }
            async fn keep_awake_pulse(&self) -> CoreResult<()> {
                self.inner.keep_awake_pulse().await
            }
            async fn sleep_hid_and_display(&self) -> CoreResult<()> {
                self.inner.sleep_hid_and_display().await
            }
            async fn display_status(&self) -> CoreResult<Value> {
                self.inner.display_status().await
            }
            async fn read_ax(
                &self,
                m: Option<Duration>,
                f: bool,
                o: bool,
                r: bool,
            ) -> CoreResult<(u64, AxScreen)> {
                self.inner.read_ax(m, f, o, r).await
            }
            async fn push_file(
                &self,
                l: &Path,
                r: &str,
                d: FileDomain,
                i: Option<&str>,
                t: FileTransport,
            ) -> CoreResult<u64> {
                self.inner.push_file(l, r, d, i, t).await
            }
            async fn pull_file(
                &self,
                r: &str,
                l: &Path,
                o: bool,
                d: FileDomain,
                i: Option<&str>,
                t: FileTransport,
            ) -> CoreResult<u64> {
                self.inner.pull_file(r, l, o, d, i, t).await
            }
            async fn syslog_start(
                &self,
                pid: Option<u32>,
            ) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.inner.syslog_start(pid).await
            }
            async fn syslog_read(
                &self,
                f: &SyslogFilter,
            ) -> CoreResult<Vec<agent_iphone_protocol::SyslogEntry>> {
                self.inner.syslog_read(f).await
            }
            async fn syslog_stop(&self) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.inner.syslog_stop().await
            }
            async fn syslog_status(&self) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.inner.syslog_status().await
            }
            async fn record_start(
                &self,
                o: PathBuf,
                d: i64,
                r: u16,
                m: Option<f64>,
            ) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.inner.record_start(o, d, r, m).await
            }
            async fn record_stop(&self) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.inner.record_stop().await
            }
            async fn record_status(&self) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.inner.record_status().await
            }
        }

        let failing_backend = Arc::new(FailingScreenshotBackend {
            inner: Arc::new(MockPhoneBackend::default()),
            fail_screenshot: AtomicBool::new(true),
        });
        let tmp2 = tempfile::tempdir().unwrap();
        let mut policy2 = ControlPolicy::new(true, false);
        policy2.min_action_interval_ms = 0.0;
        let client2 =
            PhoneClient::new(failing_backend, policy2).with_runtime_dir(tmp2.path().to_path_buf());
        let batch_obs_err = client2
            .batch_with_options(
                &[serde_json::json!({ "action": "home" })],
                None,
                &BatchOptions {
                    observe_after: true,
                    ..Default::default()
                },
            )
            .await
            .expect("observe_after failure must NOT discard executed batch results");
        assert_eq!(batch_obs_err["ok"], false);
        assert_eq!(batch_obs_err["steps_executed"], 1);
        assert_eq!(batch_obs_err["results"][0]["result"]["ok"], true);
        assert!(batch_obs_err["observation"].is_null());
        assert_eq!(
            batch_obs_err["observe_after_error"]["error"],
            "SCREENSHOT_FAILED"
        );
    }

    #[tokio::test]
    async fn c52_preflight_vs_post_dispatch_device_locked_kill_switch_and_quarantine() {
        let tmp = tempfile::tempdir().unwrap();
        let mock = Arc::new(MockPhoneBackend::default());
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = PhoneClient::new(Arc::clone(&mock) as Arc<dyn PhoneBackend>, policy)
            .with_runtime_dir(tmp.path().to_path_buf());

        // A. Preflight lock refusal (lock screen visible in AX before dispatch) ->
        //    NO kill switch latch, NO taint, NO quarantine, ActionEffect::NotSent.
        mock.ax_screen.lock().await.elements = vec![
            make_ax_element(
                "ls-flashlight",
                "button",
                Some("손전등"),
                None,
                agent_iphone_protocol::AxRect {
                    x: 40.0,
                    y: 720.0,
                    w: 50.0,
                    h: 50.0,
                },
                false,
                false,
            ),
            make_ax_element(
                "ls-camera",
                "button",
                Some("카메라"),
                None,
                agent_iphone_protocol::AxRect {
                    x: 300.0,
                    y: 720.0,
                    w: 50.0,
                    h: 50.0,
                },
                false,
                false,
            ),
        ];
        let err_pre = client
            .act(&PhoneAction {
                action: Some("tap".into()),
                x: Some(500.0),
                y: Some(1000.0),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(err_pre.code(), "DEVICE_LOCKED");
        assert!(!client.kill_switch().is_tripped());
        assert!(!client.taint_tracker().is_tainted());
        assert!(
            !client
                .quarantine()
                .is_quarantined("MOCK-00008140-0000000000000001")
        );
        assert_eq!(
            client.journal().last().unwrap().effect,
            ActionEffect::NotSent
        );

        // A2. Locked `launch_app` is also refused in preflight without latching anything.
        let err_launch_pre = client
            .act(&PhoneAction {
                action: Some("launch_app".into()),
                bundle_id: Some("com.apple.Preferences".into()),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(err_launch_pre.code(), "DEVICE_LOCKED");
        assert!(!client.kill_switch().is_tripped());
        assert!(!client.taint_tracker().is_tainted());
        assert!(
            !client
                .quarantine()
                .is_quarantined("MOCK-00008140-0000000000000001")
        );
        assert_eq!(
            client.journal().last().unwrap().effect,
            ActionEffect::NotSent
        );

        // B. Post-dispatch DEVICE_LOCKED (returned by backend) also classifies as NotSent
        //    and NEVER auto-latches kill switch, session taint, or HID quarantine.
        mock.ax_screen.lock().await.elements.clear();
        *mock.locked.lock().await = Some(true);
        let err_post = client
            .act(&PhoneAction {
                action: Some("tap".into()),
                x: Some(500.0),
                y: Some(1000.0),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(err_post.code(), "DEVICE_LOCKED");
        assert!(!client.kill_switch().is_tripped());
        assert!(!client.taint_tracker().is_tainted());
        assert!(
            !client
                .quarantine()
                .is_quarantined("MOCK-00008140-0000000000000001")
        );
        assert_eq!(
            client.journal().last().unwrap().effect,
            ActionEffect::NotSent
        );
    }

    #[tokio::test]
    async fn c44_shorter_second_read_list_replaces_stale_higher_ax_refs() {
        let tmp = tempfile::tempdir().unwrap();
        let mock = Arc::new(MockPhoneBackend::default());
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = PhoneClient::new(Arc::clone(&mock) as Arc<dyn PhoneBackend>, policy)
            .with_runtime_dir(tmp.path().to_path_buf());

        // First read_list populates @e1..@e3 (3 elements).
        let (res1, ok1, fatal1, vars1) = client
            .run_flow_steps(
                &[serde_json::json!({ "action": "read_list" })],
                None,
                &BatchOptions::default(),
                0,
                Map::new(),
                0,
            )
            .await;
        assert!(ok1, "{res1:?}");
        assert!(!fatal1);
        assert!(lookup_flow_var(&vars1, "__ax_refs.@e3").is_some());

        // Shrink the AX tree to 1 element and run a second read_list with the existing vars.
        mock.ax_screen.lock().await.elements.truncate(1);
        let (res2, ok2, fatal2, vars2) = client
            .run_flow_steps(
                &[serde_json::json!({ "action": "read_list" })],
                None,
                &BatchOptions::default(),
                1,
                vars1,
                0,
            )
            .await;
        assert!(ok2, "{res2:?}");
        assert!(!fatal2);
        assert!(lookup_flow_var(&vars2, "__ax_refs.@e1").is_some());
        assert!(
            lookup_flow_var(&vars2, "__ax_refs.@e2").is_none(),
            "shorter second read_list must clear stale @e2 ref"
        );
        assert!(
            lookup_flow_var(&vars2, "__ax_refs.@e3").is_none(),
            "shorter second read_list must clear stale @e3 ref"
        );
    }

    #[tokio::test]
    async fn gpt_p1_nested_when_schema_error_aborts_parent_and_strict_observe_when_validation() {
        let tmp = tempfile::tempdir().unwrap();
        let mock = Arc::new(MockPhoneBackend::default());
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = PhoneClient::new(Arc::clone(&mock) as Arc<dyn PhoneBackend>, policy)
            .with_runtime_dir(tmp.path().to_path_buf());

        // 1. Malformed nested action inside `when.then` MUST propagate fatal_schema_error
        //    and abort subsequent parent steps even under `stop_on_error = false`!
        let nested_bad = client
            .batch_with_options(
                &[
                    serde_json::json!({
                        "action": "when",
                        "condition": { "label": "Wi-Fi" },
                        "then": [
                            { "action": "tap", "x": "bad-coord" },
                            { "action": "home" }
                        ]
                    }),
                    serde_json::json!({ "action": "home" }),
                ],
                None,
                &BatchOptions {
                    stop_on_error: false,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(nested_bad["ok"], false, "{nested_bad}");
        assert_eq!(
            nested_bad["steps_executed"], 1,
            "parent batch must abort after nested schema parse error: {nested_bad}"
        );
        assert!(
            mock.actions.lock().await.is_empty(),
            "neither nested nor parent trailing home mutation may execute after schema error"
        );

        // 2. Malformed `observe` step options MUST return INVALID_PARAMS and abort batch
        //    instead of silently falling back to ObserveOptions::default().
        let bad_obs = client
            .batch_with_options(
                &[
                    serde_json::json!({ "action": "observe", "max_dim": "not-an-int" }),
                    serde_json::json!({ "action": "home" }),
                ],
                None,
                &BatchOptions {
                    stop_on_error: false,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(bad_obs["ok"], false);
        assert_eq!(bad_obs["steps_executed"], 1);
        assert_eq!(bad_obs["results"][0]["error"]["error"], "INVALID_PARAMS");
        assert!(mock.actions.lock().await.is_empty());

        // 3. Non-array `then` / `else` branch in `when` MUST fail with INVALID_PARAMS and abort.
        let bad_when = client
            .batch_with_options(
                &[
                    serde_json::json!({
                        "action": "when",
                        "condition": { "label": "Wi-Fi" },
                        "then": { "action": "home" }
                    }),
                    serde_json::json!({ "action": "home" }),
                ],
                None,
                &BatchOptions {
                    stop_on_error: false,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(bad_when["ok"], false);
        assert_eq!(bad_when["steps_executed"], 1);
        assert_eq!(bad_when["results"][0]["error"]["error"], "INVALID_PARAMS");
        assert!(mock.actions.lock().await.is_empty());

        // 4. Malformed supplied condition fields (`exact: "true"`, `count_gte: "2"`, `label: 123`)
        //    MUST fail with INVALID_PARAMS + fatal_schema_error BEFORE evaluating branch!
        for bad_cond_step in [
            serde_json::json!({
                "action": "when",
                "condition": { "label": "Wi-Fi", "exact": "true" },
                "then": [{ "action": "home" }]
            }),
            serde_json::json!({
                "action": "when",
                "condition": { "label": "Wi-Fi", "count_gte": "2" },
                "then": [{ "action": "home" }]
            }),
            serde_json::json!({
                "action": "when",
                "condition": { "label": 123 },
                "then": [{ "action": "home" }]
            }),
        ] {
            let res = client
                .batch_with_options(
                    &[bad_cond_step, serde_json::json!({ "action": "home" })],
                    None,
                    &BatchOptions {
                        stop_on_error: false,
                        ..Default::default()
                    },
                )
                .await
                .unwrap();
            assert_eq!(res["ok"], false, "{res}");
            assert_eq!(res["steps_executed"], 1, "{res}");
            assert_eq!(res["results"][0]["error"]["error"], "INVALID_PARAMS");
            assert!(mock.actions.lock().await.is_empty());
        }
    }

    #[tokio::test]
    async fn wave4b_clipboard_restore_warning_and_failed_refresh_invalidates_flow_refs() {
        use std::sync::atomic::{AtomicBool, Ordering};

        // 1. `clipboard_restore_warning` propagates into `type_text`, `fill`, and `fill_secret` JSON!
        let tmp = tempfile::tempdir().unwrap();
        let mock = Arc::new(MockPhoneBackend::default());
        *mock.clipboard_restore_warning.lock().await =
            Some("clipboard restore mismatched after paste".to_string());
        let mem = Arc::new(crate::secrets::InMemorySecretProvider::new());
        mem.insert("tok", b"secret-123".to_vec());
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = PhoneClient::new(Arc::clone(&mock) as Arc<dyn PhoneBackend>, policy)
            .with_runtime_dir(tmp.path().to_path_buf())
            .with_secret_provider(mem);

        let tt_res = client
            .act(&PhoneAction {
                action: Some("type_text".into()),
                text: Some("hello".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(
            tt_res["clipboard_restore_warning"],
            "clipboard restore mismatched after paste"
        );

        let fill_res = client
            .act(&PhoneAction {
                action: Some("fill".into()),
                text: Some("world".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(
            fill_res["clipboard_restore_warning"],
            "clipboard restore mismatched after paste"
        );

        // `fill_secret` refuses clipboard/pasteboard injection to prevent secret leakage,
        // while HID injection still surfaces any backend clipboard_restore_warning.
        let pb_sec_err = client
            .fill_secret(&crate::secrets::FillSecretRequest {
                handle: crate::secrets::SecretHandle::new("memory", "tok"),
                clear: false,
                submit: false,
                type_method: Some("pasteboard".into()),
                session_key: None,
                approval_card_id: None,
                require_human_approval: false,
            })
            .await
            .unwrap_err();
        assert_eq!(pb_sec_err.code(), "POLICY_REFUSED");

        let sec_res = client
            .fill_secret(&crate::secrets::FillSecretRequest {
                handle: crate::secrets::SecretHandle::new("memory", "tok"),
                clear: false,
                submit: false,
                type_method: Some("hid".into()),
                session_key: None,
                approval_card_id: None,
                require_human_approval: false,
            })
            .await
            .unwrap();
        assert_eq!(
            sec_res["clipboard_restore_warning"],
            "clipboard restore mismatched after paste"
        );

        // 2. When a flow `observe` or `read_list` refresh fails under `stop_on_error = false`,
        //    flow refs AND cached observation/anchors are invalidated so a subsequent `tap @e1`
        //    fails closed with `STALE_OBSERVATION` instead of clicking stale coordinates!
        struct FlakyRefreshBackend {
            inner: Arc<MockPhoneBackend>,
            fail_screenshot: AtomicBool,
            fail_ax: AtomicBool,
        }

        #[async_trait::async_trait]
        impl PhoneBackend for FlakyRefreshBackend {
            fn platform(&self) -> &'static str {
                self.inner.platform()
            }
            async fn list_devices(&self) -> CoreResult<Vec<DiscoveredDevice>> {
                self.inner.list_devices().await
            }
            async fn status(&self) -> CoreResult<agent_iphone_protocol::PhysicalDeviceInfo> {
                self.inner.status().await
            }
            async fn screenshot(&self, jpeg: bool) -> CoreResult<Vec<u8>> {
                if self.fail_screenshot.load(Ordering::SeqCst) {
                    return Err(CoreError::coded("SCREENSHOT_FAILED", "simulated failure"));
                }
                self.inner.screenshot(jpeg).await
            }
            async fn list_apps(
                &self,
                h: bool,
                i: bool,
                q: Option<&str>,
            ) -> CoreResult<Vec<agent_iphone_protocol::AppInfoEntry>> {
                self.inner.list_apps(h, i, q).await
            }
            async fn launch_app(
                &self,
                b: &str,
                a: &[String],
                k: bool,
                e: Option<&std::collections::HashMap<String, String>>,
            ) -> CoreResult<u32> {
                self.inner.launch_app(b, a, k, e).await
            }
            async fn terminate_app(&self, b: &str) -> CoreResult<Vec<u32>> {
                self.inner.terminate_app(b).await
            }
            async fn icons(&self) -> CoreResult<Vec<agent_iphone_protocol::IconEntry>> {
                self.inner.icons().await
            }
            async fn rotate(&self, d: &str) -> CoreResult<String> {
                self.inner.rotate(d).await
            }
            async fn tap(&self, x: u16, y: u16) -> CoreResult<()> {
                self.inner.tap(x, y).await
            }
            async fn double_tap(&self, x: u16, y: u16) -> CoreResult<()> {
                self.inner.double_tap(x, y).await
            }
            async fn long_press(&self, x: u16, y: u16, h: f64) -> CoreResult<()> {
                self.inner.long_press(x, y, h).await
            }
            async fn drag(
                &self,
                x1: u16,
                y1: u16,
                x2: u16,
                y2: u16,
                d: f64,
                s: usize,
            ) -> CoreResult<()> {
                self.inner.drag(x1, y1, x2, y2, d, s).await
            }
            async fn pinch(
                &self,
                cx: u16,
                cy: u16,
                sc: f64,
                r: f64,
                d: f64,
                s: usize,
            ) -> CoreResult<()> {
                self.inner.pinch(cx, cy, sc, r, d, s).await
            }
            async fn type_text(&self, t: &str, m: &str, c: bool, s: bool) -> CoreResult<String> {
                self.inner.type_text(t, m, c, s).await
            }
            async fn press_key(&self, k: &str, c: usize) -> CoreResult<()> {
                self.inner.press_key(k, c).await
            }
            async fn press_button(&self, b: HardwareButton, h: u64) -> CoreResult<()> {
                self.inner.press_button(b, h).await
            }
            async fn keep_awake_pulse(&self) -> CoreResult<()> {
                self.inner.keep_awake_pulse().await
            }
            async fn sleep_hid_and_display(&self) -> CoreResult<()> {
                self.inner.sleep_hid_and_display().await
            }
            async fn display_status(&self) -> CoreResult<Value> {
                self.inner.display_status().await
            }
            async fn read_ax(
                &self,
                m: Option<Duration>,
                f: bool,
                o: bool,
                r: bool,
            ) -> CoreResult<(u64, AxScreen)> {
                if self.fail_ax.load(Ordering::SeqCst) {
                    return Err(CoreError::coded("AX_FAILED", "simulated ax failure"));
                }
                self.inner.read_ax(m, f, o, r).await
            }
            async fn push_file(
                &self,
                l: &Path,
                r: &str,
                d: FileDomain,
                i: Option<&str>,
                t: FileTransport,
            ) -> CoreResult<u64> {
                self.inner.push_file(l, r, d, i, t).await
            }
            async fn pull_file(
                &self,
                r: &str,
                l: &Path,
                o: bool,
                d: FileDomain,
                i: Option<&str>,
                t: FileTransport,
            ) -> CoreResult<u64> {
                self.inner.pull_file(r, l, o, d, i, t).await
            }
            async fn syslog_start(
                &self,
                p: Option<u32>,
            ) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.inner.syslog_start(p).await
            }
            async fn syslog_read(
                &self,
                f: &SyslogFilter,
            ) -> CoreResult<Vec<agent_iphone_protocol::SyslogEntry>> {
                self.inner.syslog_read(f).await
            }
            async fn syslog_stop(&self) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.inner.syslog_stop().await
            }
            async fn syslog_status(&self) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.inner.syslog_status().await
            }
            async fn record_start(
                &self,
                o: PathBuf,
                d: i64,
                r: u16,
                m: Option<f64>,
            ) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.inner.record_start(o, d, r, m).await
            }
            async fn record_stop(&self) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.inner.record_stop().await
            }
            async fn record_status(&self) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.inner.record_status().await
            }
        }

        let flaky_inner = Arc::new(MockPhoneBackend::default());
        let flaky = Arc::new(FlakyRefreshBackend {
            inner: Arc::clone(&flaky_inner),
            fail_screenshot: AtomicBool::new(false),
            fail_ax: AtomicBool::new(false),
        });
        let tmp2 = tempfile::tempdir().unwrap();
        let mut policy2 = ControlPolicy::new(true, false);
        policy2.min_action_interval_ms = 0.0;
        let client2 = PhoneClient::new(Arc::clone(&flaky) as Arc<dyn PhoneBackend>, policy2)
            .with_runtime_dir(tmp2.path().to_path_buf());

        // Populate a valid observation first.
        client2
            .observe(&ObserveOptions {
                include_image: false,
                ..Default::default()
            })
            .await
            .unwrap();
        // Now make screenshot fail on the flow's `observe` refresh step -> tap @e1 MUST fail
        // with STALE_OBSERVATION instead of tapping stale cached anchors!
        flaky.fail_screenshot.store(true, Ordering::SeqCst);
        let stale_obs_flow = client2
            .batch_with_options(
                &[
                    serde_json::json!({ "action": "observe", "include_image": false }),
                    serde_json::json!({ "action": "tap", "ref": "@e1" }),
                ],
                None,
                &BatchOptions {
                    stop_on_error: false,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(stale_obs_flow["ok"], false, "{stale_obs_flow}");
        assert_eq!(
            stale_obs_flow["results"][1]["error"]["error"],
            "STALE_OBSERVATION"
        );
        assert!(
            flaky_inner.actions.lock().await.is_empty(),
            "stale @e1 tap after failed observe MUST NOT execute"
        );

        // Same for failed `read_list` refresh!
        flaky.fail_screenshot.store(false, Ordering::SeqCst);
        flaky.fail_ax.store(true, Ordering::SeqCst);
        let stale_ax_flow = client2
            .batch_with_options(
                &[
                    serde_json::json!({ "action": "read_list" }),
                    serde_json::json!({ "action": "tap", "ref": "@e1" }),
                ],
                None,
                &BatchOptions {
                    stop_on_error: false,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(stale_ax_flow["ok"], false, "{stale_ax_flow}");
        assert_eq!(
            stale_ax_flow["results"][1]["error"]["error"],
            "STALE_OBSERVATION"
        );
        assert!(
            flaky_inner.actions.lock().await.is_empty(),
            "stale @e1 tap after failed read_list MUST NOT execute"
        );
    }

    #[tokio::test]
    async fn observe_wait_stable_falls_back_gracefully_when_hid_gate_is_audio_only() {
        let tmp = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        // Audio-only HID gate produces no HEVC video frames (`live_stream_health() == None`).
        *backend.mock_stream_health.lock().await = None;

        let client = PhoneClient::new(
            Arc::clone(&backend) as Arc<dyn PhoneBackend>,
            ControlPolicy::new(true, false),
        )
        .with_runtime_dir(tmp.path().to_path_buf());

        let obs = client
            .observe(&ObserveOptions {
                wait_stable: true,
                stable_settle: Some(0.02),
                stable_poll_interval: Some(0.01),
                stable_timeout: Some(5.0),
                elements_mode: Some("none".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(!obs.observation_id.is_empty());
        assert!(
            backend.screenshot_count.load(Ordering::Relaxed) >= 2,
            "audio-only gate (no live video MotionMeter) must fall back to visual-diff screenshot polling"
        );
    }

    #[tokio::test]
    async fn idle_watchdog_sleeps_every_new_hid_activity_regardless_of_tick_jitter() {
        let tmp = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = PhoneClient::new(Arc::clone(&backend) as Arc<dyn PhoneBackend>, policy)
            .with_runtime_dir(tmp.path().to_path_buf());
        let cfg = IdleLifecycleConfig {
            idle_stream_timeout_ms: 45_000,
            idle_keep_awake_timeout_ms: 0,
        };

        async fn sleep_calls(backend: &MockPhoneBackend) -> usize {
            backend
                .actions
                .lock()
                .await
                .iter()
                .filter(|a| a.kind == "sleep_hid_and_display")
                .count()
        }

        // 0. Before any HID activity, watchdog tick is a no-op.
        let a0 = client.run_idle_watchdog_tick(cfg).await;
        assert!(!a0.sleep_hid_display);
        assert_eq!(sleep_calls(&backend).await, 0);

        // 1. First HID tap -> backdate past 45s -> sleeps once, second tick does not repeat.
        client
            .dispatch_ipc_method(
                "act",
                serde_json::json!({ "action": "tap", "x": 100.0, "y": 200.0 }),
            )
            .await
            .unwrap();
        {
            let mut st = client.state.lock().await;
            st.last_hid_stream_activity_at = Some(Instant::now() - Duration::from_secs(50));
        }
        let a1 = client.run_idle_watchdog_tick(cfg).await;
        assert!(a1.sleep_hid_display);
        assert_eq!(sleep_calls(&backend).await, 1);

        let a1_repeat = client.run_idle_watchdog_tick(cfg).await;
        assert!(!a1_repeat.sleep_hid_display);
        assert_eq!(sleep_calls(&backend).await, 1);

        // 2. Second HID tap AFTER a previous sleep, with >5s tick jitter before the next tick!
        //    (Previously `elapsed_ms < 5_000` failed to clear `slept_since_activity` and got stuck.)
        client
            .dispatch_ipc_method(
                "act",
                serde_json::json!({ "action": "tap", "x": 120.0, "y": 220.0 }),
            )
            .await
            .unwrap();
        {
            let mut st = client.state.lock().await;
            // Simulate 7s elapsed before the watchdog wakes up (missed <5s window).
            st.last_hid_stream_activity_at = Some(Instant::now() - Duration::from_secs(7));
        }
        let a2_early = client.run_idle_watchdog_tick(cfg).await;
        assert!(!a2_early.sleep_hid_display);
        assert_eq!(sleep_calls(&backend).await, 1);

        {
            let mut st = client.state.lock().await;
            st.last_hid_stream_activity_at = Some(Instant::now() - Duration::from_secs(46));
        }
        let a2_due = client.run_idle_watchdog_tick(cfg).await;
        assert!(
            a2_due.sleep_hid_display,
            "second HID activity MUST sleep after idle timeout even if first tick saw >5s elapsed"
        );
        assert_eq!(sleep_calls(&backend).await, 2);

        // 3. Concurrent HID activity arriving while a sleep is in-flight is NOT suppressed.
        let gen_before = client.state.lock().await.hid_stream_activity_gen;
        client
            .dispatch_ipc_method(
                "act",
                serde_json::json!({ "action": "tap", "x": 140.0, "y": 240.0 }),
            )
            .await
            .unwrap();
        // Simulate an older in-flight sleep finishing after the new tap bumped the generation.
        client.mark_hid_stream_slept(gen_before).await;
        {
            let mut st = client.state.lock().await;
            st.last_hid_stream_activity_at = Some(Instant::now() - Duration::from_secs(46));
        }
        let a3 = client.run_idle_watchdog_tick(cfg).await;
        assert!(a3.sleep_hid_display);
        assert_eq!(sleep_calls(&backend).await, 3);
    }

    #[tokio::test]
    async fn read_only_rpcs_do_not_reset_hid_stream_idle_timer_while_preserving_daemon_idle_seconds()
     {
        let tmp = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = PhoneClient::new(Arc::clone(&backend) as Arc<dyn PhoneBackend>, policy)
            .with_runtime_dir(tmp.path().to_path_buf());
        let cfg = IdleLifecycleConfig {
            idle_stream_timeout_ms: 45_000,
            idle_keep_awake_timeout_ms: 0,
        };

        // 1. Trigger a HID tap so the HID/display stream timer starts.
        client
            .dispatch_ipc_method(
                "act",
                serde_json::json!({ "action": "tap", "x": 100.0, "y": 200.0 }),
            )
            .await
            .unwrap();

        // 2. Age both timestamps past the 45s stream idle timeout.
        {
            let mut st = client.state.lock().await;
            let aged = Instant::now() - Duration::from_secs(50);
            st.last_activity_at = Some(aged);
            st.last_hid_stream_activity_at = Some(aged);
        }

        // 3. Call read-only RPCs (`observe`, `read`, `status`, `apps`, `find`, `wait_ready`).
        client
            .dispatch_ipc_method("observe", serde_json::json!({ "elements": "none" }))
            .await
            .unwrap();
        client
            .dispatch_ipc_method("read", serde_json::json!({}))
            .await
            .unwrap();
        client
            .dispatch_ipc_method("status", serde_json::json!({}))
            .await
            .unwrap();
        client
            .dispatch_ipc_method("apps", serde_json::json!({}))
            .await
            .unwrap();
        client
            .dispatch_ipc_method(
                "find",
                serde_json::json!({ "selector": { "label": "Settings" } }),
            )
            .await
            .unwrap();
        client
            .dispatch_ipc_method("wait_ready", serde_json::json!({ "timeout": 0.1 }))
            .await
            .unwrap();

        // General daemon `idle_seconds` WAS refreshed by read-only RPCs.
        let health = client.daemon_health().await;
        let idle_secs = health["idle_seconds"].as_f64().unwrap();
        assert!(
            idle_secs < 5.0,
            "read-only RPCs must keep refreshing general daemon idle_seconds, got {idle_secs}"
        );

        // Yet the HID/display stream idle timer was NOT reset, so the watchdog still sleeps it!
        let action = client.run_idle_watchdog_tick(cfg).await;
        assert!(
            action.sleep_hid_display,
            "read-only RPCs must NOT reset the 45s HID/display idle stream timer"
        );
        let sleep_count = backend
            .actions
            .lock()
            .await
            .iter()
            .filter(|a| a.kind == "sleep_hid_and_display")
            .count();
        assert_eq!(sleep_count, 1);
    }

    #[tokio::test]
    async fn launch_app_coredevice_10004_does_not_taint_session() {
        struct Launch10004Backend {
            inner: MockPhoneBackend,
            fail_launch: std::sync::atomic::AtomicBool,
        }

        #[async_trait::async_trait]
        impl PhoneBackend for Launch10004Backend {
            fn platform(&self) -> &'static str {
                "ios"
            }
            async fn list_devices(&self) -> CoreResult<Vec<DiscoveredDevice>> {
                self.inner.list_devices().await
            }
            async fn status(&self) -> CoreResult<agent_iphone_protocol::PhysicalDeviceInfo> {
                self.inner.status().await
            }
            async fn screenshot(&self, jpeg: bool) -> CoreResult<Vec<u8>> {
                self.inner.screenshot(jpeg).await
            }
            async fn list_apps(
                &self,
                h: bool,
                i: bool,
                q: Option<&str>,
            ) -> CoreResult<Vec<agent_iphone_protocol::AppInfoEntry>> {
                self.inner.list_apps(h, i, q).await
            }
            async fn launch_app(
                &self,
                b: &str,
                a: &[String],
                k: bool,
                e: Option<&HashMap<String, String>>,
            ) -> CoreResult<u32> {
                if self.fail_launch.load(Ordering::SeqCst) {
                    return Err(CoreError::Protocol(
                        agent_iphone_protocol::ProtocolError::AppLaunchFailed {
                            bundle_id: b.to_string(),
                            code: Some(10004),
                            message: "The process identifier of the launched application could not be determined. It may have already terminated.".into(),
                        },
                    ));
                }
                self.inner.launch_app(b, a, k, e).await
            }
            async fn terminate_app(&self, b: &str) -> CoreResult<Vec<u32>> {
                self.inner.terminate_app(b).await
            }
            async fn icons(&self) -> CoreResult<Vec<agent_iphone_protocol::IconEntry>> {
                self.inner.icons().await
            }
            async fn rotate(&self, d: &str) -> CoreResult<String> {
                self.inner.rotate(d).await
            }
            async fn tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
                self.inner.tap(hx, hy).await
            }
            async fn double_tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
                self.inner.double_tap(hx, hy).await
            }
            async fn long_press(&self, hx: u16, hy: u16, h: f64) -> CoreResult<()> {
                self.inner.long_press(hx, hy, h).await
            }
            async fn drag(
                &self,
                x1: u16,
                y1: u16,
                x2: u16,
                y2: u16,
                d: f64,
                s: usize,
            ) -> CoreResult<()> {
                self.inner.drag(x1, y1, x2, y2, d, s).await
            }
            async fn pinch(
                &self,
                cx: u16,
                cy: u16,
                sc: f64,
                r: f64,
                d: f64,
                s: usize,
            ) -> CoreResult<()> {
                self.inner.pinch(cx, cy, sc, r, d, s).await
            }
            async fn type_text(&self, t: &str, m: &str, c: bool, s: bool) -> CoreResult<String> {
                self.inner.type_text(t, m, c, s).await
            }
            async fn press_key(&self, k: &str, c: usize) -> CoreResult<()> {
                self.inner.press_key(k, c).await
            }
            async fn press_button(&self, b: HardwareButton, d: u64) -> CoreResult<()> {
                self.inner.press_button(b, d).await
            }
            async fn push_file(
                &self,
                l: &Path,
                r: &str,
                d: FileDomain,
                i: Option<&str>,
                t: FileTransport,
            ) -> CoreResult<u64> {
                self.inner.push_file(l, r, d, i, t).await
            }
            async fn pull_file(
                &self,
                r: &str,
                l: &Path,
                o: bool,
                d: FileDomain,
                i: Option<&str>,
                t: FileTransport,
            ) -> CoreResult<u64> {
                self.inner.pull_file(r, l, o, d, i, t).await
            }
            async fn read_ax(
                &self,
                m: Option<Duration>,
                f: bool,
                o: bool,
                r: bool,
            ) -> CoreResult<(u64, AxScreen)> {
                self.inner.read_ax(m, f, o, r).await
            }
            async fn syslog_start(
                &self,
                p: Option<u32>,
            ) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.inner.syslog_start(p).await
            }
            async fn syslog_read(
                &self,
                f: &SyslogFilter,
            ) -> CoreResult<Vec<agent_iphone_protocol::SyslogEntry>> {
                self.inner.syslog_read(f).await
            }
            async fn syslog_stop(&self) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.inner.syslog_stop().await
            }
            async fn syslog_status(&self) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.inner.syslog_status().await
            }
            async fn keep_awake_pulse(&self) -> CoreResult<()> {
                self.inner.keep_awake_pulse().await
            }
            async fn sleep_hid_and_display(&self) -> CoreResult<()> {
                self.inner.sleep_hid_and_display().await
            }
            async fn display_status(&self) -> CoreResult<Value> {
                self.inner.display_status().await
            }
            async fn record_start(
                &self,
                o: PathBuf,
                d: i64,
                r: u16,
                m: Option<f64>,
            ) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.inner.record_start(o, d, r, m).await
            }
            async fn record_stop(&self) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.inner.record_stop().await
            }
            async fn record_status(&self) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.inner.record_status().await
            }
        }

        let tmp = tempfile::tempdir().unwrap();
        let backend = Arc::new(Launch10004Backend {
            inner: MockPhoneBackend::default(),
            fail_launch: std::sync::atomic::AtomicBool::new(true),
        });
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = PhoneClient::new(Arc::clone(&backend) as Arc<dyn PhoneBackend>, policy)
            .with_runtime_dir(tmp.path().to_path_buf());

        let err = client
            .act(&PhoneAction {
                action: Some("launch_app".into()),
                bundle_id: Some("kr.co.ypbooks.mapp".into()),
                kill_existing: true,
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(err.code(), "APP_LAUNCH_FAILED");
        assert!(
            !client.is_tainted(),
            "CoreDeviceError 10004 launch failure must NEVER taint the session"
        );
        assert_eq!(
            client.journal().last().unwrap().effect,
            ActionEffect::NotSent
        );

        // Subsequent launch_app succeeds immediately without needing clear-taint.
        backend.fail_launch.store(false, Ordering::SeqCst);
        let ok = client
            .act(&PhoneAction {
                action: Some("launch_app".into()),
                bundle_id: Some("kr.co.ypbooks.mapp".into()),
                kill_existing: false,
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(ok["ok"], true);
    }

    #[tokio::test]
    async fn clear_taint_syncs_across_daemon_ipc_and_shared_runtime_dir() {
        let tmp = tempfile::tempdir().unwrap();
        let mut policy_a = ControlPolicy::new(true, false);
        policy_a.min_action_interval_ms = 0.0;
        let mcp_or_daemon = PhoneClient::new(Arc::new(MockPhoneBackend::default()), policy_a)
            .with_runtime_dir(tmp.path().to_path_buf());

        let mut policy_b = ControlPolicy::new(true, false);
        policy_b.min_action_interval_ms = 0.0;
        let external_cli = PhoneClient::new(Arc::new(MockPhoneBackend::default()), policy_b)
            .with_runtime_dir(tmp.path().to_path_buf());

        // 1. Daemon/MCP marks tainted -> writes session_taint.json.
        mcp_or_daemon
            .taint_tracker()
            .mark_tainted("transport timeout during tap", Some(1));
        assert!(mcp_or_daemon.is_tainted());
        assert!(external_cli.is_tainted());

        // 2. Unauthenticated RPC dispatch("clear_taint") MUST fail closed.
        let unauth_err = mcp_or_daemon
            .dispatch("clear_taint", serde_json::json!({ "force": true }))
            .await
            .unwrap_err();
        assert_eq!(unauth_err.code(), "CLEAR_TAINT_LOCAL_CLI_ONLY");
        assert!(mcp_or_daemon.is_tainted());

        // 3. Fresh observe automatically clears taint across shared runtime_dir without manual CLI!
        mcp_or_daemon
            .observe(&ObserveOptions {
                include_image: false,
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(!mcp_or_daemon.is_tainted());
        assert!(
            !external_cli.is_tainted(),
            "external CLI must immediately observe auto-cleared taint via session_taint.json"
        );
        let ok = mcp_or_daemon
            .act(&PhoneAction {
                action: Some("home".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(ok["ok"], true);

        // 4. Daemon IPC `dispatch_with_peer` with operator PeerCredentials clears taint directly!
        mcp_or_daemon
            .taint_tracker()
            .mark_tainted("simulated drop 2", Some(2));
        let peer = PeerCredentials {
            uid: None,
            gid: None,
            pid: Some(std::process::id()),
        };
        let req_obs = mcp_or_daemon
            .dispatch_with_peer(
                "clear_taint",
                serde_json::json!({ "force": false }),
                Some(peer),
            )
            .await
            .unwrap_err();
        assert_eq!(req_obs.code(), "TAINT_REQUIRES_OBSERVE");

        let rpc_cleared = mcp_or_daemon
            .dispatch_with_peer(
                "clear_taint",
                serde_json::json!({ "force": true }),
                Some(peer),
            )
            .await
            .unwrap();
        assert_eq!(rpc_cleared["ok"], true);
        assert_eq!(rpc_cleared["taint"]["tainted"], false);
        assert!(!mcp_or_daemon.is_tainted());
        assert!(!external_cli.is_tainted());
    }

    #[tokio::test]
    async fn ax_press_dismiss_button_ignores_sliding_banner_refreshes_hid_gate_and_retries() {
        struct SlidingBannerPopupBackend {
            inner: MockPhoneBackend,
            read_count: std::sync::atomic::AtomicUsize,
            tap_count: std::sync::atomic::AtomicUsize,
            sleep_count: std::sync::atomic::AtomicUsize,
            dismiss_on_second_tap: std::sync::atomic::AtomicBool,
        }

        #[async_trait::async_trait]
        impl PhoneBackend for SlidingBannerPopupBackend {
            fn platform(&self) -> &'static str {
                "ios"
            }
            fn is_mock(&self) -> bool {
                false
            }
            async fn list_devices(&self) -> CoreResult<Vec<DiscoveredDevice>> {
                self.inner.list_devices().await
            }
            async fn status(&self) -> CoreResult<agent_iphone_protocol::PhysicalDeviceInfo> {
                self.inner.status().await
            }
            async fn screenshot(&self, jpeg: bool) -> CoreResult<Vec<u8>> {
                self.inner.screenshot(jpeg).await
            }
            async fn list_apps(
                &self,
                h: bool,
                i: bool,
                q: Option<&str>,
            ) -> CoreResult<Vec<agent_iphone_protocol::AppInfoEntry>> {
                self.inner.list_apps(h, i, q).await
            }
            async fn launch_app(
                &self,
                b: &str,
                a: &[String],
                k: bool,
                e: Option<&HashMap<String, String>>,
            ) -> CoreResult<u32> {
                self.inner.launch_app(b, a, k, e).await
            }
            async fn terminate_app(&self, b: &str) -> CoreResult<Vec<u32>> {
                self.inner.terminate_app(b).await
            }
            async fn icons(&self) -> CoreResult<Vec<agent_iphone_protocol::IconEntry>> {
                self.inner.icons().await
            }
            async fn rotate(&self, d: &str) -> CoreResult<String> {
                self.inner.rotate(d).await
            }
            async fn tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
                self.tap_with_hold(hx, hy, DEFAULT_TAP_HOLD_SECS).await
            }
            async fn tap_with_hold(&self, hx: u16, hy: u16, hold_secs: f64) -> CoreResult<()> {
                let n = self.tap_count.fetch_add(1, Ordering::SeqCst) + 1;
                if n >= 2 && self.dismiss_on_second_tap.load(Ordering::SeqCst) {
                    // Simulate popup closing after HID gate refresh + retry!
                    let mut scr = self.inner.ax_screen.lock().await;
                    scr.elements
                        .retain(|e| e.label.as_deref() != Some("메인 팝업 닫기 버튼"));
                    scr.element_count = scr.elements.len();
                }
                self.inner.tap_with_hold(hx, hy, hold_secs).await
            }
            async fn double_tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
                self.inner.double_tap(hx, hy).await
            }
            async fn long_press(&self, hx: u16, hy: u16, h: f64) -> CoreResult<()> {
                self.inner.long_press(hx, hy, h).await
            }
            async fn drag(
                &self,
                x1: u16,
                y1: u16,
                x2: u16,
                y2: u16,
                d: f64,
                s: usize,
            ) -> CoreResult<()> {
                self.inner.drag(x1, y1, x2, y2, d, s).await
            }
            async fn pinch(
                &self,
                cx: u16,
                cy: u16,
                sc: f64,
                r: f64,
                d: f64,
                s: usize,
            ) -> CoreResult<()> {
                self.inner.pinch(cx, cy, sc, r, d, s).await
            }
            async fn type_text(&self, t: &str, m: &str, c: bool, s: bool) -> CoreResult<String> {
                self.inner.type_text(t, m, c, s).await
            }
            async fn press_key(&self, k: &str, c: usize) -> CoreResult<()> {
                self.inner.press_key(k, c).await
            }
            async fn press_button(&self, b: HardwareButton, d: u64) -> CoreResult<()> {
                self.inner.press_button(b, d).await
            }
            async fn push_file(
                &self,
                l: &Path,
                r: &str,
                d: FileDomain,
                i: Option<&str>,
                t: FileTransport,
            ) -> CoreResult<u64> {
                self.inner.push_file(l, r, d, i, t).await
            }
            async fn pull_file(
                &self,
                r: &str,
                l: &Path,
                o: bool,
                d: FileDomain,
                i: Option<&str>,
                t: FileTransport,
            ) -> CoreResult<u64> {
                self.inner.pull_file(r, l, o, d, i, t).await
            }
            async fn read_ax(
                &self,
                _m: Option<Duration>,
                _f: bool,
                _o: bool,
                _r: bool,
            ) -> CoreResult<(u64, AxScreen)> {
                let idx = self.read_count.fetch_add(1, Ordering::SeqCst);
                let mut scr = self.inner.ax_screen.lock().await.clone();
                // Rotate unrelated top banner text on every AX read (simulating an auto-advancing carousel).
                if let Some(banner) = scr.elements.iter_mut().find(|e| e.id == "top_banner") {
                    banner.label = Some(format!("프로모션 배너 {}/5", (idx % 5) + 1));
                }
                scr.element_count = scr.elements.len();
                Ok((idx as u64 + 1, scr))
            }
            async fn syslog_start(
                &self,
                p: Option<u32>,
            ) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.inner.syslog_start(p).await
            }
            async fn syslog_read(
                &self,
                f: &SyslogFilter,
            ) -> CoreResult<Vec<agent_iphone_protocol::SyslogEntry>> {
                self.inner.syslog_read(f).await
            }
            async fn syslog_stop(&self) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.inner.syslog_stop().await
            }
            async fn syslog_status(&self) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.inner.syslog_status().await
            }
            async fn keep_awake_pulse(&self) -> CoreResult<()> {
                self.inner.keep_awake_pulse().await
            }
            async fn sleep_hid_and_display(&self) -> CoreResult<()> {
                self.sleep_count.fetch_add(1, Ordering::SeqCst);
                self.inner.sleep_hid_and_display().await
            }
            async fn display_status(&self) -> CoreResult<Value> {
                self.inner.display_status().await
            }
            async fn record_start(
                &self,
                o: PathBuf,
                d: i64,
                r: u16,
                m: Option<f64>,
            ) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.inner.record_start(o, d, r, m).await
            }
            async fn record_stop(&self) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.inner.record_stop().await
            }
            async fn record_status(&self) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.inner.record_status().await
            }
        }

        let tmp = tempfile::tempdir().unwrap();
        let inner = MockPhoneBackend::default();
        {
            let mut scr = inner.ax_screen.lock().await;
            scr.elements = vec![
                make_ax_element(
                    "top_banner",
                    "image",
                    Some("프로모션 배너 1/5"),
                    None,
                    agent_iphone_protocol::AxRect {
                        x: 0.0,
                        y: 100.0,
                        w: 393.0,
                        h: 180.0,
                    },
                    false,
                    false,
                ),
                make_ax_element(
                    "popup_close",
                    "button",
                    Some("메인 팝업 닫기 버튼"),
                    None,
                    agent_iphone_protocol::AxRect {
                        x: 320.0,
                        y: 720.0,
                        w: 44.0,
                        h: 44.0,
                    },
                    false,
                    false,
                ),
            ];
            scr.element_count = 2;
        }
        let backend = Arc::new(SlidingBannerPopupBackend {
            inner,
            read_count: std::sync::atomic::AtomicUsize::new(0),
            tap_count: std::sync::atomic::AtomicUsize::new(0),
            sleep_count: std::sync::atomic::AtomicUsize::new(0),
            dismiss_on_second_tap: std::sync::atomic::AtomicBool::new(false),
        });
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = PhoneClient::new(Arc::clone(&backend) as Arc<dyn PhoneBackend>, policy)
            .with_runtime_dir(tmp.path().to_path_buf());

        // 1. Even though the top banner keeps sliding, both taps fail to close the popup ->
        //    MUST refresh HID gate, retry, and report AX_PRESS_NO_EFFECT (NOT false-positive ok:true!).
        let noop = client
            .act(&PhoneAction {
                action: Some("ax_press".into()),
                label: Some("메인 팝업 닫기 버튼".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(noop["ok"], false);
        assert_eq!(noop["error"], "AX_PRESS_NO_EFFECT");
        assert_eq!(noop["hid_gate_refreshed"], true);
        assert_eq!(backend.sleep_count.load(Ordering::SeqCst), 1);
        assert_eq!(backend.tap_count.load(Ordering::SeqCst), 2);

        // 2. When HID gate refresh heals the second tap and closes the popup -> succeeds & verifies!
        backend.tap_count.store(0, Ordering::SeqCst);
        backend.sleep_count.store(0, Ordering::SeqCst);
        backend.dismiss_on_second_tap.store(true, Ordering::SeqCst);
        let healed = client
            .act(&PhoneAction {
                action: Some("ax_press".into()),
                label: Some("메인 팝업 닫기 버튼".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(healed["ok"], true);
        assert_eq!(healed["verified"], true);
        assert_eq!(healed["hid_gate_refreshed"], true);
        assert_eq!(backend.sleep_count.load(Ordering::SeqCst), 1);
        assert_eq!(backend.tap_count.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn doctor_reset_stream_and_orphaned_display_stream_marker_auto_heal() {
        struct NonMockTrackingBackend {
            inner: MockPhoneBackend,
            sleep_calls: std::sync::atomic::AtomicUsize,
            reset_calls: std::sync::atomic::AtomicUsize,
        }

        #[async_trait::async_trait]
        impl PhoneBackend for NonMockTrackingBackend {
            fn platform(&self) -> &'static str {
                "ios"
            }
            async fn list_devices(&self) -> CoreResult<Vec<DiscoveredDevice>> {
                self.inner.list_devices().await
            }
            async fn status(&self) -> CoreResult<agent_iphone_protocol::PhysicalDeviceInfo> {
                self.inner.status().await
            }
            async fn screenshot(&self, jpeg: bool) -> CoreResult<Vec<u8>> {
                self.inner.screenshot(jpeg).await
            }
            async fn list_apps(
                &self,
                h: bool,
                i: bool,
                q: Option<&str>,
            ) -> CoreResult<Vec<agent_iphone_protocol::AppInfoEntry>> {
                self.inner.list_apps(h, i, q).await
            }
            async fn launch_app(
                &self,
                b: &str,
                a: &[String],
                k: bool,
                e: Option<&HashMap<String, String>>,
            ) -> CoreResult<u32> {
                self.inner.launch_app(b, a, k, e).await
            }
            async fn terminate_app(&self, b: &str) -> CoreResult<Vec<u32>> {
                self.inner.terminate_app(b).await
            }
            async fn icons(&self) -> CoreResult<Vec<IconEntry>> {
                self.inner.icons().await
            }
            async fn rotate(&self, d: &str) -> CoreResult<String> {
                self.inner.rotate(d).await
            }
            async fn tap(&self, x: u16, y: u16) -> CoreResult<()> {
                self.inner.tap(x, y).await
            }
            async fn double_tap(&self, x: u16, y: u16) -> CoreResult<()> {
                self.inner.double_tap(x, y).await
            }
            async fn long_press(&self, x: u16, y: u16, h: f64) -> CoreResult<()> {
                self.inner.long_press(x, y, h).await
            }
            async fn drag(
                &self,
                x1: u16,
                y1: u16,
                x2: u16,
                y2: u16,
                d: f64,
                s: usize,
            ) -> CoreResult<()> {
                self.inner.drag(x1, y1, x2, y2, d, s).await
            }
            async fn pinch(
                &self,
                cx: u16,
                cy: u16,
                sc: f64,
                r: f64,
                d: f64,
                s: usize,
            ) -> CoreResult<()> {
                self.inner.pinch(cx, cy, sc, r, d, s).await
            }
            async fn type_text(&self, t: &str, m: &str, c: bool, s: bool) -> CoreResult<String> {
                self.inner.type_text(t, m, c, s).await
            }
            async fn press_key(&self, k: &str, c: usize) -> CoreResult<()> {
                self.inner.press_key(k, c).await
            }
            async fn press_button(&self, b: HardwareButton, h: u64) -> CoreResult<()> {
                self.inner.press_button(b, h).await
            }
            async fn keep_awake_pulse(&self) -> CoreResult<()> {
                self.inner.keep_awake_pulse().await
            }
            async fn sleep_hid_and_display(&self) -> CoreResult<()> {
                self.sleep_calls.fetch_add(1, Ordering::SeqCst);
                self.inner.sleep_hid_and_display().await
            }
            async fn reset_display_stream(&self) -> CoreResult<()> {
                self.reset_calls.fetch_add(1, Ordering::SeqCst);
                self.inner.reset_display_stream().await
            }
            async fn display_status(&self) -> CoreResult<Value> {
                self.inner.display_status().await
            }
            async fn read_ax(
                &self,
                m: Option<Duration>,
                f: bool,
                o: bool,
                r: bool,
            ) -> CoreResult<(u64, AxScreen)> {
                self.inner.read_ax(m, f, o, r).await
            }
            async fn push_file(
                &self,
                l: &Path,
                r: &str,
                d: FileDomain,
                i: Option<&str>,
                t: FileTransport,
            ) -> CoreResult<u64> {
                self.inner.push_file(l, r, d, i, t).await
            }
            async fn pull_file(
                &self,
                r: &str,
                l: &Path,
                o: bool,
                d: FileDomain,
                i: Option<&str>,
                t: FileTransport,
            ) -> CoreResult<u64> {
                self.inner.pull_file(r, l, o, d, i, t).await
            }
            async fn syslog_start(
                &self,
                p: Option<u32>,
            ) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.inner.syslog_start(p).await
            }
            async fn syslog_read(
                &self,
                f: &SyslogFilter,
            ) -> CoreResult<Vec<agent_iphone_protocol::SyslogEntry>> {
                self.inner.syslog_read(f).await
            }
            async fn syslog_stop(&self) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.inner.syslog_stop().await
            }
            async fn syslog_status(&self) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.inner.syslog_status().await
            }
            async fn record_start(
                &self,
                o: PathBuf,
                d: i64,
                r: u16,
                m: Option<f64>,
            ) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.inner.record_start(o, d, r, m).await
            }
            async fn record_stop(&self) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.inner.record_stop().await
            }
            async fn record_status(&self) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.inner.record_status().await
            }
        }

        let tmp = tempfile::tempdir().unwrap();
        let backend = Arc::new(NonMockTrackingBackend {
            inner: MockPhoneBackend::default(),
            sleep_calls: std::sync::atomic::AtomicUsize::new(0),
            reset_calls: std::sync::atomic::AtomicUsize::new(0),
        });
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = PhoneClient::new(Arc::clone(&backend) as Arc<dyn PhoneBackend>, policy)
            .with_runtime_dir(tmp.path().to_path_buf());
        let marker_path = tmp.path().join(ACTIVE_DISPLAY_STREAM_FILENAME);

        // 1. Read-only exit teardown does ZERO backend I/O.
        client.teardown_on_process_exit().await;
        assert_eq!(backend.sleep_calls.load(Ordering::SeqCst), 0);
        assert_eq!(backend.reset_calls.load(Ordering::SeqCst), 0);

        // 2. `doctor(reset_stream=true, device_checks=false)` force-resets the display stream.
        let doc = client.doctor(true, false).await.unwrap();
        assert_eq!(doc["ok"], true);
        assert_eq!(doc["checks"]["stream_reset"]["ok"], true);
        assert_eq!(backend.reset_calls.load(Ordering::SeqCst), 1);

        // 3. HID tap writes the active stream marker, and `teardown_on_process_exit` sleeps
        //    DisplayService + removes the marker cleanly.
        client
            .act(&PhoneAction {
                action: Some("tap".into()),
                x: Some(100.0),
                y: Some(200.0),
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(
            marker_path.exists(),
            "HID activity must persist active_display_stream.json crash marker"
        );
        client.teardown_on_process_exit().await;
        assert_eq!(backend.sleep_calls.load(Ordering::SeqCst), 1);
        assert!(
            !marker_path.exists(),
            "teardown_on_process_exit must remove active_display_stream.json"
        );

        // 4. Orphaned marker from a dead PID (simulating SIGKILL) is auto-healed on `status()`.
        let dead_marker = serde_json::json!({
            "pid": u32::MAX,
            "started_at_ms": 1,
        });
        std::fs::write(&marker_path, serde_json::to_vec(&dead_marker).unwrap()).unwrap();
        let _ = client.status().await.unwrap();
        assert_eq!(
            backend.reset_calls.load(Ordering::SeqCst),
            2,
            "status() must auto-reset DisplayService when an orphaned dead-PID marker exists"
        );
        assert!(!marker_path.exists());

        // 5. Force-release clears another session's control lock AND resets DisplayService.
        client
            .control_lock(
                "acquire",
                Some("foreign-session"),
                Some("other-agent"),
                Some("stuck"),
                Some(300),
                false,
            )
            .await
            .unwrap();
        let forced = client
            .force_release_control_lock_local_operator(true)
            .await
            .unwrap();
        assert!(forced.ok);
        assert!(forced.control_lock.is_none());
        assert_eq!(forced.keep_awake_active, Some(false));
        assert_eq!(backend.reset_calls.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn enrich_vision_elements_preserves_ax_values_and_recognizes_omega_roles() {
        let ax_screen = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: Vec::new(),
            element_count: 3,
            elements: vec![
                AxElement {
                    id: "sw1".into(),
                    role: "switch".into(),
                    label: Some("Wi-Fi".into()),
                    value: Some("1".into()),
                    identifier: Some("WIFI_SW".into()),
                    hint: None,
                    frame: Some(agent_iphone_protocol::AxRect {
                        x: 20.0,
                        y: 120.0,
                        w: 353.0,
                        h: 44.0,
                    }),
                    traits: vec!["button".into()],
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
                },
                AxElement {
                    id: "sw2".into(),
                    role: "switch".into(),
                    label: Some("Bluetooth".into()),
                    value: Some("0".into()),
                    identifier: Some("BT_SW".into()),
                    hint: None,
                    frame: Some(agent_iphone_protocol::AxRect {
                        x: 20.0,
                        y: 180.0,
                        w: 353.0,
                        h: 44.0,
                    }),
                    traits: vec!["button".into()],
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
                },
                AxElement {
                    id: "sf1".into(),
                    role: "searchField".into(),
                    label: Some("Search".into()),
                    value: Some("hello".into()),
                    identifier: Some("SEARCH_BAR".into()),
                    hint: None,
                    frame: Some(agent_iphone_protocol::AxRect {
                        x: 20.0,
                        y: 60.0,
                        w: 353.0,
                        h: 36.0,
                    }),
                    traits: vec![],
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
                },
            ],
        };

        assert!(is_interactive_role("search_field"));
        assert!(is_interactive_role("nav_back_close"));
        assert!(is_interactive_role("chip_or_link"));
        assert!(is_interactive_role("keyboard_key"));
        assert!(is_interactive_role("media_map_control"));
        assert!(is_interactive_role("icon_button"));
        assert!(is_interactive_role("secure_text_field"));

        let mut elements = vec![
            UiElement::new(
                "@e1",
                "Wi-Fi",
                Bounds {
                    x: 60,
                    y: 360,
                    width: 1059,
                    height: 132,
                },
                "text",
                Some(0.95),
                "ocr",
            ),
            UiElement::new(
                "@e2",
                "Search",
                Bounds {
                    x: 60,
                    y: 180,
                    width: 1059,
                    height: 108,
                },
                "search_field",
                Some(0.92),
                "aether_omega",
            ),
        ];

        enrich_vision_elements_with_ax(&mut elements, &ax_screen, 1179, 2556, None);

        let wifi = elements.iter().find(|e| e.label == "Wi-Fi").expect("Wi-Fi");
        assert_eq!(wifi.value.as_deref(), Some("1"));

        let bt = elements
            .iter()
            .find(|e| e.label == "Bluetooth")
            .expect("missed AX Bluetooth switch");
        assert_eq!(bt.value.as_deref(), Some("0"));
        assert_eq!(bt.confidence, Some(1.0));

        // Omega `search_field` must NOT get a duplicate AX `searchField` appended over it
        let search_matches: Vec<_> = elements.iter().filter(|e| e.label == "Search").collect();
        assert_eq!(search_matches.len(), 1);
        assert_eq!(search_matches[0].value.as_deref(), Some("hello"));
    }

    #[tokio::test]
    async fn observe_roi_filters_ax_scrubs_cached_otp_and_rejects_invalid_wait_stable_durations() {
        let tmp = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        backend.ax_screen.lock().await.elements = vec![
            AxElement {
                id: "otp1".into(),
                role: "staticText".into(),
                label: Some("Your verification code is 839201".into()),
                value: None,
                identifier: None,
                hint: None,
                frame: Some(agent_iphone_protocol::AxRect {
                    x: 20.0,
                    y: 100.0,
                    w: 300.0,
                    h: 40.0,
                }),
                traits: vec![],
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
            },
            AxElement {
                id: "lower1".into(),
                role: "button".into(),
                label: Some("Continue".into()),
                value: None,
                identifier: None,
                hint: None,
                frame: Some(agent_iphone_protocol::AxRect {
                    x: 20.0,
                    y: 700.0,
                    w: 300.0,
                    h: 44.0,
                }),
                traits: vec!["button".into()],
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
            },
        ];
        let client = PhoneClient::new(
            Arc::clone(&backend) as Arc<dyn PhoneBackend>,
            ControlPolicy::new(true, false),
        )
        .with_runtime_dir(tmp.path().to_path_buf());

        // 1. Negative / NaN wait_stable timeout returns INVALID_PARAMS without panicking
        let bad = client
            .observe(&ObserveOptions {
                wait_stable: true,
                stable_timeout: Some(-1.0),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(bad.code(), "INVALID_PARAMS");

        // 2. ROI-scoped AX mode only returns elements inside the region (mock PNG is 393x852)
        let obs_ax = client
            .observe(&ObserveOptions {
                elements_mode: Some("ax".into()),
                region: Some(RegionCrop {
                    x: 0,
                    y: 600,
                    width: 393,
                    height: 252,
                }),
                include_image: false,
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(obs_ax.elements.len(), 1);
        assert_eq!(obs_ax.elements[0].label, "Continue");

        // 3. Cached `last_ax_elements` has OTP digits scrubbed
        let cached_ax = client.state.lock().await.last_ax_elements.clone();
        assert!(
            !cached_ax
                .iter()
                .filter_map(|e| e.label.as_deref())
                .any(|s| s.contains("839201")),
            "raw OTP code must be scrubbed before caching last_ax_elements"
        );

        // 4. Screenshot saved on disk is 0600 on Unix
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&obs_ax.screenshot_path)
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }
    }

    #[tokio::test]
    async fn core_safety_guards_slider_lock_fill_secret_unlock_dry_run_diagnose_and_idempotency() {
        let tmp = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        backend.ax_screen.lock().await.elements = vec![AxElement {
            id: "lock_hint".into(),
            role: "staticText".into(),
            label: Some("Press home to unlock".into()),
            value: None,
            identifier: None,
            hint: None,
            frame: Some(agent_iphone_protocol::AxRect {
                x: 80.0,
                y: 780.0,
                w: 220.0,
                h: 24.0,
            }),
            traits: vec![],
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
        }];

        // 1. `slider` and `fill_secret` both fail closed with DEVICE_LOCKED on lock screen
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let secret_provider = Arc::new(crate::InMemorySecretProvider::new());
        secret_provider.insert("pin", b"123456".to_vec());
        let client = PhoneClient::new(Arc::clone(&backend) as Arc<dyn PhoneBackend>, policy)
            .with_runtime_dir(tmp.path().to_path_buf())
            .with_secret_provider(secret_provider.clone());

        let slider_err = client
            .act(&PhoneAction {
                action: Some("slider".into()),
                target_ratio: Some(0.5),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(slider_err.code(), "DEVICE_LOCKED");

        let secret_locked_err = client
            .fill_secret(&FillSecretRequest {
                handle: crate::SecretHandle::new("memory", "pin"),
                clear: false,
                submit: false,
                type_method: None,
                session_key: None,
                approval_card_id: None,
                require_human_approval: false,
            })
            .await
            .unwrap_err();
        assert_eq!(secret_locked_err.code(), "DEVICE_LOCKED");

        // 2. `fill_secret` rejects pasteboard/clipboard type_method
        let pb_err = client
            .fill_secret(&FillSecretRequest {
                handle: crate::SecretHandle::new("memory", "pin"),
                clear: false,
                submit: false,
                type_method: Some("pasteboard".into()),
                session_key: None,
                approval_card_id: None,
                require_human_approval: false,
            })
            .await
            .unwrap_err();
        assert_eq!(pb_err.code(), "POLICY_REFUSED");

        // 3. `unlock_with_passcode` honors dry_run without touching the device
        let dry_client = PhoneClient::new(
            Arc::clone(&backend) as Arc<dyn PhoneBackend>,
            ControlPolicy::new(true, true),
        )
        .with_runtime_dir(tmp.path().to_path_buf())
        .with_secret_provider(secret_provider);
        let dry_res = dry_client
            .unlock_with_passcode(&UnlockRequest {
                passcode: crate::SecretHandle::new("memory", "pin"),
                session_key: None,
            })
            .await
            .unwrap();
        assert_eq!(dry_res["ok"], true);
        assert_eq!(dry_res["dry_run"], true);

        // 4. `diagnose()` redacts LAN IPs / UDIDs / emails and writes 0600 file
        let diag = client.diagnose(None).await.unwrap();
        let report_path = PathBuf::from(diag["report_path"].as_str().unwrap());
        assert!(report_path.is_file());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&report_path)
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }
        let sample = serde_json::json!({
            "udid": "00008140-001234567890ABCD",
            "ip": "192.168.1.42",
            "msg": "contact alice@example.com at 10.0.0.5"
        });
        let scrubbed = redact_diagnose_value(&sample);
        assert_eq!(scrubbed["udid"], "[REDACTED_UDID]");
        assert_eq!(scrubbed["ip"], "[REDACTED_IP]");
        let scrubbed_msg = scrubbed["msg"].as_str().unwrap();
        assert!(!scrubbed_msg.contains("alice@example.com"));
        assert!(!scrubbed_msg.contains("10.0.0.5"));
        assert!(
            scrubbed_msg.contains("<redacted:email>") || scrubbed_msg.contains("[REDACTED_EMAIL]"),
            "email must be redacted in diagnose payload: {scrubbed_msg}"
        );
        assert!(scrubbed_msg.contains("[REDACTED_IP]"));

        // 5. `audit.jsonl` is blocked by confine_host_path_in_runtime_dir
        assert!(
            client
                .confine_host_path_in_runtime_dir(&tmp.path().join("audit.jsonl"), false)
                .is_err()
        );

        // 6. Unlocked screen: test observation invalidation, infinite observe_delay, idempotency pause guard
        backend.ax_screen.lock().await.elements.clear();
        let obs1 = client
            .observe(&ObserveOptions {
                elements_mode: Some("none".into()),
                include_image: false,
                ..Default::default()
            })
            .await
            .unwrap();

        // Infinite observe_delay returns INVALID_PARAMS
        let inf_err = client
            .act(&PhoneAction {
                action: Some("tap".into()),
                x: Some(0.5),
                y: Some(0.5),
                coord_space: Some("normalized".into()),
                observe_delay: Some(f64::INFINITY),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(inf_err.code(), "INVALID_PARAMS");

        // Mutating act with observe_after=false invalidates observation_id for subsequent acts
        let act1 = client
            .act(&PhoneAction {
                action: Some("tap".into()),
                x: Some(0.5),
                y: Some(0.5),
                coord_space: Some("normalized".into()),
                observation_id: Some(obs1.observation_id.clone()),
                request_id: Some("req-idem-1".into()),
                observe_after: false,
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(act1["ok"], true);

        let stale_err = client
            .act(&PhoneAction {
                action: Some("tap".into()),
                x: Some(0.5),
                y: Some(0.5),
                coord_space: Some("normalized".into()),
                observation_id: Some(obs1.observation_id.clone()),
                observe_after: false,
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(stale_err.code(), "STALE_OBSERVATION");

        // Pausing blocks replaying the cached request_id
        client.pause(Some("human check".into())).await.unwrap();
        let paused_replay = client
            .act(&PhoneAction {
                action: Some("tap".into()),
                x: Some(0.5),
                y: Some(0.5),
                coord_space: Some("normalized".into()),
                request_id: Some("req-idem-1".into()),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert!(matches!(
            paused_replay.code(),
            "PAUSED_BY_HUMAN" | "TAKEOVER_ACTIVE"
        ));
    }

    #[tokio::test]
    async fn wait_evaluates_all_predicates_with_and_and_wait_auth_checks_admission() {
        let tmp = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        backend.ax_screen.lock().await.elements = vec![
            AxElement {
                id: "done1".into(),
                role: "staticText".into(),
                label: Some("Done".into()),
                value: None,
                identifier: Some("DONE_ID".into()),
                hint: None,
                frame: Some(agent_iphone_protocol::AxRect {
                    x: 20.0,
                    y: 200.0,
                    w: 200.0,
                    h: 40.0,
                }),
                traits: vec![],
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
            },
            AxElement {
                id: "spin1".into(),
                role: "staticText".into(),
                label: Some("Loading".into()),
                value: None,
                identifier: Some("SPINNER_ID".into()),
                hint: None,
                frame: Some(agent_iphone_protocol::AxRect {
                    x: 20.0,
                    y: 260.0,
                    w: 200.0,
                    h: 40.0,
                }),
                traits: vec![],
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
            },
            AxElement {
                id: "extra1".into(),
                role: "button".into(),
                label: Some("OK".into()),
                value: None,
                identifier: Some("OK_ID".into()),
                hint: None,
                frame: Some(agent_iphone_protocol::AxRect {
                    x: 20.0,
                    y: 320.0,
                    w: 200.0,
                    h: 40.0,
                }),
                traits: vec!["button".into()],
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
            },
        ];
        let client = PhoneClient::new(
            Arc::clone(&backend) as Arc<dyn PhoneBackend>,
            ControlPolicy::new(true, false),
        )
        .with_runtime_dir(tmp.path().to_path_buf());

        // 1. Combined `text: "Done"` + `gone_text: "Loading"` must NOT match while "Loading" is present
        let res_blocked = client
            .wait(&WaitOptions {
                text: Some("Done".into()),
                gone_text: Some("Loading".into()),
                timeout: Some(0.2),
                interval: Some(0.1),
                include_image: false,
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(res_blocked["matched"], false);

        // 2. `gone_identifier: "SPINNER_ID"` must NOT match while SPINNER_ID exists
        let res_id_blocked = client
            .wait(&WaitOptions {
                text: Some("Done".into()),
                gone_identifier: Some("SPINNER_ID".into()),
                timeout: Some(0.2),
                interval: Some(0.1),
                include_image: false,
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(res_id_blocked["matched"], false);

        // 3. Remove spinner -> combined predicates now match!
        backend
            .ax_screen
            .lock()
            .await
            .elements
            .retain(|e| e.identifier.as_deref() != Some("SPINNER_ID"));
        let res_ok = client
            .wait(&WaitOptions {
                text: Some("Done".into()),
                gone_text: Some("Loading".into()),
                gone_identifier: Some("SPINNER_ID".into()),
                timeout: Some(1.0),
                interval: Some(0.1),
                include_image: false,
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(res_ok["matched"], true);

        // 4. `wait_auth` enforces control lock admission before sleeping HID
        client
            .control_lock(
                "acquire",
                Some("owner-a"),
                Some("A"),
                Some("work"),
                Some(60),
                false,
            )
            .await
            .unwrap();
        let locked_err = client
            .wait_auth(&WaitAuthOptions {
                session_key: Some("owner-b".into()),
                until_unlocked: true,
                timeout: Some(1.0),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(locked_err.code(), "CONTROL_LOCKED");

        // 5. `wait_auth` rejects negative timeout without panicking
        let bad_wa = client
            .wait_auth(&WaitAuthOptions {
                session_key: Some("owner-a".into()),
                until_unlocked: true,
                timeout: Some(-5.0),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(bad_wa.code(), "INVALID_PARAMS");
    }

    #[tokio::test]
    async fn rpc_pause_estop_and_kill_switch_never_latch_manual_lock() {
        let tmp = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = PhoneClient::new(backend, policy).with_runtime_dir(tmp.path().to_path_buf());

        // 1. RPC `pause` / `phone_pause` releases HID without latching `PAUSED_BY_HUMAN`.
        let paused = client
            .dispatch_ipc_method(
                "phone_pause",
                serde_json::json!({ "reason": "user typing" }),
            )
            .await
            .unwrap();
        assert_eq!(paused["ok"], true);
        assert_eq!(paused["paused"], false);
        assert_eq!(paused["hid_released"], true);
        assert!(!client.policy().is_paused().0);
        assert!(!client.takeover_guard().status().in_takeover);

        // 2. RPC `estop` trigger is refused with OPERATOR_ONLY so agents cannot latch estop.
        let estop_err = client
            .dispatch_ipc_method(
                "phone_estop",
                serde_json::json!({ "action": "trigger", "reason": "agent" }),
            )
            .await
            .unwrap_err();
        assert_eq!(estop_err.code(), "OPERATOR_ONLY");
        assert!(!client.estop_status().unwrap().active);

        // 3. RPC `kill_switch` trip is disabled and never trips or blocks.
        let ks = client
            .dispatch_ipc_method(
                "phone_kill_switch",
                serde_json::json!({ "action": "trip", "reason": "agent" }),
            )
            .await
            .unwrap();
        assert_eq!(ks["ok"], true);
        assert_eq!(ks["disabled"], true);
        assert_eq!(ks["kill_switch"]["tripped"], false);
        assert!(!client.kill_switch().is_tripped());

        // 4. Subsequent `act` still succeeds immediately.
        assert_eq!(
            client
                .act(&PhoneAction {
                    action: Some("home".into()),
                    ..Default::default()
                })
                .await
                .unwrap()["ok"],
            true
        );

        // 5. `resume_local_operator` clears pause, per-device estop, kill-switch, quarantine, and taint.
        let dev_dir = tmp.path().join("devices").join("00008140-dev1");
        let dev_lock = ControlLock::for_runtime_dir(true, &dev_dir);
        dev_lock.trigger_estop("leftover").unwrap();
        client.kill_switch().trip("leftover");
        client.taint_tracker().mark_tainted("leftover", None);
        client
            .quarantine()
            .mark_quarantined("00008140-dev1", "leftover")
            .unwrap();
        client.pause(Some("stopped by user".into())).await.unwrap();

        client.resume_local_operator().await.unwrap();
        assert!(!client.policy().is_paused().0);
        assert!(!client.kill_switch().is_tripped());
        assert!(!client.taint_tracker().is_tainted());
        assert!(!client.quarantine().is_quarantined("00008140-dev1"));
        assert!(!dev_lock.is_estopped());
    }

    #[tokio::test]
    async fn read_app_only_preserves_out_of_process_webview_elements_via_app_pid() {
        use agent_iphone_protocol::AxRect;
        let tmp = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        {
            let mut scr = backend.ax_screen.lock().await;
            scr.apps = vec![agent_iphone_protocol::AxAppInfo {
                name: Some("Safari".to_string()),
                pid: 2001,
                bundle_id: Some("com.apple.mobilesafari".to_string()),
            }];
            scr.elements = vec![
                AxElement {
                    id: "native_bar".to_string(),
                    role: "text_field".to_string(),
                    label: Some("Address".to_string()),
                    value: None,
                    identifier: None,
                    hint: None,
                    frame: Some(AxRect {
                        x: 10.0,
                        y: 50.0,
                        w: 370.0,
                        h: 40.0,
                    }),
                    traits: vec![],
                    enabled: true,
                    selected: false,
                    focused: false,
                    parent: None,
                    depth: 1,
                    pid: 2001,
                    app_pid: Some(2001),
                    on_screen: true,
                    raw: None,
                    key: None,
                },
                AxElement {
                    id: "webview_btn".to_string(),
                    role: "button".to_string(),
                    label: Some("Checkout".to_string()),
                    value: None,
                    identifier: None,
                    hint: None,
                    frame: Some(AxRect {
                        x: 40.0,
                        y: 300.0,
                        w: 300.0,
                        h: 48.0,
                    }),
                    traits: vec!["button".to_string()],
                    enabled: true,
                    selected: false,
                    focused: false,
                    parent: Some("native_bar".to_string()),
                    depth: 3,
                    // Out-of-process WKWebView WebContent child PID differs from front_pid,
                    // while `app_pid` identifies the owning foreground application.
                    pid: 9876,
                    app_pid: Some(2001),
                    on_screen: true,
                    raw: None,
                    key: None,
                },
                AxElement {
                    id: "springboard_badge".to_string(),
                    role: "button".to_string(),
                    label: Some("Status".to_string()),
                    value: None,
                    identifier: None,
                    hint: None,
                    frame: Some(AxRect {
                        x: 0.0,
                        y: 0.0,
                        w: 60.0,
                        h: 20.0,
                    }),
                    traits: vec![],
                    enabled: true,
                    selected: false,
                    focused: false,
                    parent: None,
                    depth: 1,
                    pid: 50,
                    app_pid: Some(50),
                    on_screen: true,
                    raw: None,
                    key: None,
                },
            ];
            scr.element_count = scr.elements.len();
        }
        let client = PhoneClient::new(
            Arc::clone(&backend) as Arc<dyn PhoneBackend>,
            ControlPolicy::new(false, false),
        )
        .with_runtime_dir(tmp.path().to_path_buf());

        let res = client.read(true, false, false, false, None).await.unwrap();
        let ids: Vec<&str> = res["elements"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|e| e["id"].as_str())
            .collect();
        assert_eq!(ids, vec!["native_bar", "webview_btn"]);
        assert_eq!(res["element_count"], 2);
    }

    #[test]
    fn scroll_bar_indicators_en_and_kr_are_exempt_from_tap_occlusion() {
        use agent_iphone_protocol::AxRect;
        let make_el = |id: &str, role: &str, label: &str, frame: AxRect| AxElement {
            id: id.to_string(),
            role: role.to_string(),
            label: Some(label.to_string()),
            value: None,
            identifier: None,
            hint: None,
            frame: Some(frame),
            traits: vec![],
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
        };
        let target = make_el(
            "allow_btn",
            "button",
            "Allow",
            AxRect {
                x: 100.0,
                y: 400.0,
                w: 200.0,
                h: 48.0,
            },
        );
        let en_bar = make_el(
            "sb_en",
            "slider",
            "Vertical scroll bar, 2 pages",
            AxRect {
                x: 185.0,
                y: 400.0,
                w: 30.0,
                h: 48.0,
            },
        );
        let kr_bar = make_el(
            "sb_kr",
            "adjustable",
            "세로 스크롤 막대, 3페이지",
            AxRect {
                x: 185.0,
                y: 400.0,
                w: 30.0,
                h: 48.0,
            },
        );
        let real_slider = make_el(
            "vol_slider",
            "slider",
            "Volume",
            AxRect {
                x: 185.0,
                y: 400.0,
                w: 30.0,
                h: 48.0,
            },
        );
        assert!(is_scroll_bar_indicator(&en_bar));
        assert!(is_scroll_bar_indicator(&kr_bar));
        assert!(!is_scroll_bar_indicator(&real_slider));

        // EN and KR scroll bars over the center must NOT shift the tap point off center.
        let screen_sb = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: vec![],
            elements: vec![target.clone(), en_bar, kr_bar],
            element_count: 3,
        };
        let (tx, ty) = select_safe_tap_point(&target, &screen_sb);
        assert!((tx - 200.0).abs() < 0.01 && (ty - 424.0).abs() < 0.01);

        // A real non-scrollbar slider over the center MUST still deflect the tap point.
        let screen_real = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: vec![],
            elements: vec![target.clone(), real_slider],
            element_count: 2,
        };
        let (rx, _ry) = select_safe_tap_point(&target, &screen_real);
        assert!(
            !(185.0..=215.0).contains(&rx),
            "real slider overlay should deflect tap point away from [185, 215], got {rx}"
        );
    }

    #[test]
    fn select_fill_focus_tap_point_avoids_inline_controls_and_attachment_chips() {
        use agent_iphone_protocol::AxRect;
        let field = AxElement {
            id: "composer".to_string(),
            role: "text_field".to_string(),
            label: Some("Message".to_string()),
            value: None,
            identifier: None,
            hint: None,
            frame: Some(AxRect {
                x: 20.0,
                y: 700.0,
                w: 340.0,
                h: 44.0,
            }),
            traits: vec!["text_entry".to_string()],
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
        };
        // Inline attachment chip covering the left/center-left and trailing clear/mic buttons.
        let chip = AxElement {
            id: "chip_photo".to_string(),
            role: "image".to_string(),
            label: Some("photo.jpg".to_string()),
            value: None,
            identifier: None,
            hint: None,
            frame: Some(AxRect {
                x: 24.0,
                y: 704.0,
                w: 180.0,
                h: 36.0,
            }),
            traits: vec![],
            enabled: true,
            selected: false,
            focused: false,
            parent: Some("composer".to_string()),
            depth: 2,
            pid: 100,
            app_pid: None,
            on_screen: true,
            raw: None,
            key: None,
        };
        let clear_btn = AxElement {
            id: "clear_btn".to_string(),
            role: "button".to_string(),
            label: Some("Clear text".to_string()),
            value: None,
            identifier: None,
            hint: None,
            frame: Some(AxRect {
                x: 324.0,
                y: 706.0,
                w: 32.0,
                h: 32.0,
            }),
            traits: vec!["button".to_string()],
            enabled: true,
            selected: false,
            focused: false,
            parent: Some("composer".to_string()),
            depth: 2,
            pid: 100,
            app_pid: None,
            on_screen: true,
            raw: None,
            key: None,
        };
        let screen = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: vec![],
            elements: vec![field.clone(), chip, clear_btn],
            element_count: 3,
        };

        let (fx, fy) = select_fill_focus_tap_point(&field, &screen);
        assert!(
            fx > 204.0 && fx < 324.0,
            "fill focus tap must land in unobstructed text span (204..324), got ({fx}, {fy})"
        );
        assert!(
            (700.0..=744.0).contains(&fy),
            "fill focus tap y must stay inside field, got {fy}"
        );
    }

    #[tokio::test]
    async fn open_app_settles_via_read_only_foreground_without_redispatch() {
        struct UncertainLaunchBackend {
            inner: MockPhoneBackend,
            launch_calls: std::sync::atomic::AtomicUsize,
        }
        #[async_trait::async_trait]
        impl PhoneBackend for UncertainLaunchBackend {
            fn platform(&self) -> &'static str {
                "ios"
            }
            async fn list_devices(&self) -> CoreResult<Vec<DiscoveredDevice>> {
                self.inner.list_devices().await
            }
            async fn status(&self) -> CoreResult<agent_iphone_protocol::PhysicalDeviceInfo> {
                self.inner.status().await
            }
            async fn screenshot(&self, jpeg: bool) -> CoreResult<Vec<u8>> {
                self.inner.screenshot(jpeg).await
            }
            async fn list_apps(
                &self,
                h: bool,
                i: bool,
                q: Option<&str>,
            ) -> CoreResult<Vec<agent_iphone_protocol::AppInfoEntry>> {
                self.inner.list_apps(h, i, q).await
            }
            async fn launch_app(
                &self,
                _b: &str,
                _a: &[String],
                _k: bool,
                _e: Option<&HashMap<String, String>>,
            ) -> CoreResult<u32> {
                self.launch_calls.fetch_add(1, Ordering::SeqCst);
                Err(CoreError::coded(
                    "TIMEOUT",
                    "launch_app timed out waiting for app activation",
                ))
            }
            async fn terminate_app(&self, b: &str) -> CoreResult<Vec<u32>> {
                self.inner.terminate_app(b).await
            }
            async fn icons(&self) -> CoreResult<Vec<agent_iphone_protocol::IconEntry>> {
                self.inner.icons().await
            }
            async fn rotate(&self, d: &str) -> CoreResult<String> {
                self.inner.rotate(d).await
            }
            async fn tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
                self.inner.tap(hx, hy).await
            }
            async fn double_tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
                self.inner.double_tap(hx, hy).await
            }
            async fn long_press(&self, hx: u16, hy: u16, h: f64) -> CoreResult<()> {
                self.inner.long_press(hx, hy, h).await
            }
            async fn drag(
                &self,
                x1: u16,
                y1: u16,
                x2: u16,
                y2: u16,
                d: f64,
                s: usize,
            ) -> CoreResult<()> {
                self.inner.drag(x1, y1, x2, y2, d, s).await
            }
            async fn pinch(
                &self,
                cx: u16,
                cy: u16,
                sc: f64,
                r: f64,
                d: f64,
                s: usize,
            ) -> CoreResult<()> {
                self.inner.pinch(cx, cy, sc, r, d, s).await
            }
            async fn type_text(&self, t: &str, m: &str, c: bool, s: bool) -> CoreResult<String> {
                self.inner.type_text(t, m, c, s).await
            }
            async fn press_key(&self, k: &str, c: usize) -> CoreResult<()> {
                self.inner.press_key(k, c).await
            }
            async fn press_button(&self, b: HardwareButton, d: u64) -> CoreResult<()> {
                self.inner.press_button(b, d).await
            }
            async fn push_file(
                &self,
                l: &Path,
                r: &str,
                d: FileDomain,
                i: Option<&str>,
                t: FileTransport,
            ) -> CoreResult<u64> {
                self.inner.push_file(l, r, d, i, t).await
            }
            async fn pull_file(
                &self,
                r: &str,
                l: &Path,
                o: bool,
                d: FileDomain,
                i: Option<&str>,
                t: FileTransport,
            ) -> CoreResult<u64> {
                self.inner.pull_file(r, l, o, d, i, t).await
            }
            async fn read_ax(
                &self,
                m: Option<Duration>,
                f: bool,
                o: bool,
                r: bool,
            ) -> CoreResult<(u64, AxScreen)> {
                self.inner.read_ax(m, f, o, r).await
            }
            async fn syslog_start(
                &self,
                p: Option<u32>,
            ) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.inner.syslog_start(p).await
            }
            async fn syslog_read(
                &self,
                f: &SyslogFilter,
            ) -> CoreResult<Vec<agent_iphone_protocol::SyslogEntry>> {
                self.inner.syslog_read(f).await
            }
            async fn syslog_stop(&self) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.inner.syslog_stop().await
            }
            async fn syslog_status(&self) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.inner.syslog_status().await
            }
            async fn keep_awake_pulse(&self) -> CoreResult<()> {
                self.inner.keep_awake_pulse().await
            }
            async fn sleep_hid_and_display(&self) -> CoreResult<()> {
                self.inner.sleep_hid_and_display().await
            }
            async fn display_status(&self) -> CoreResult<Value> {
                self.inner.display_status().await
            }
            async fn record_start(
                &self,
                o: std::path::PathBuf,
                d: i64,
                r: u16,
                m: Option<f64>,
            ) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.inner.record_start(o, d, r, m).await
            }
            async fn record_stop(&self) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.inner.record_stop().await
            }
            async fn record_status(&self) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.inner.record_status().await
            }
        }

        let tmp = tempfile::tempdir().unwrap();
        let backend = Arc::new(UncertainLaunchBackend {
            inner: MockPhoneBackend::default(),
            launch_calls: std::sync::atomic::AtomicUsize::new(0),
        });
        // Foreground is already com.apple.Preferences (Settings) and unlocked.
        let client = PhoneClient::new(
            Arc::clone(&backend) as Arc<dyn PhoneBackend>,
            ControlPolicy::new(true, false),
        )
        .with_runtime_dir(tmp.path().to_path_buf());

        let res = client
            .act(&PhoneAction {
                action: Some("launch_app".into()),
                bundle_id: Some("com.apple.Preferences".into()),
                ..Default::default()
            })
            .await
            .expect("uncertain launch_app should settle via read-only foreground verify");
        assert_eq!(res["ok"], true);
        assert_eq!(res["verified_by"], "foreground");
        assert_eq!(res["foreground_bundle"], "com.apple.Preferences");
        assert_eq!(
            backend.launch_calls.load(Ordering::SeqCst),
            1,
            "launch_app MUST NEVER be re-dispatched during foreground settle"
        );
        assert!(
            !client.taint_tracker().is_tainted(),
            "settled openApp must not falsely taint the session"
        );

        // Wrong app in front must fail to verify within bounded timeout.
        let unverified = client
            .verify_app_foreground_after_uncertain_launch(
                "com.example.NeverOpened",
                Duration::from_millis(80),
                Duration::from_millis(20),
            )
            .await;
        assert!(unverified.is_none());
    }

    #[tokio::test]
    async fn single_home_escape_uses_lightweight_status_when_ax_hung_while_batch_home_refuses() {
        struct HungAxBackend {
            inner: MockPhoneBackend,
            hung_ax: std::sync::atomic::AtomicBool,
        }
        #[async_trait::async_trait]
        impl PhoneBackend for HungAxBackend {
            fn platform(&self) -> &'static str {
                "ios"
            }
            async fn list_devices(&self) -> CoreResult<Vec<DiscoveredDevice>> {
                self.inner.list_devices().await
            }
            async fn status(&self) -> CoreResult<agent_iphone_protocol::PhysicalDeviceInfo> {
                self.inner.status().await
            }
            async fn screenshot(&self, jpeg: bool) -> CoreResult<Vec<u8>> {
                self.inner.screenshot(jpeg).await
            }
            async fn list_apps(
                &self,
                h: bool,
                i: bool,
                q: Option<&str>,
            ) -> CoreResult<Vec<agent_iphone_protocol::AppInfoEntry>> {
                self.inner.list_apps(h, i, q).await
            }
            async fn launch_app(
                &self,
                b: &str,
                a: &[String],
                k: bool,
                e: Option<&HashMap<String, String>>,
            ) -> CoreResult<u32> {
                self.inner.launch_app(b, a, k, e).await
            }
            async fn terminate_app(&self, b: &str) -> CoreResult<Vec<u32>> {
                self.inner.terminate_app(b).await
            }
            async fn icons(&self) -> CoreResult<Vec<agent_iphone_protocol::IconEntry>> {
                self.inner.icons().await
            }
            async fn rotate(&self, d: &str) -> CoreResult<String> {
                self.inner.rotate(d).await
            }
            async fn tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
                self.inner.tap(hx, hy).await
            }
            async fn double_tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
                self.inner.double_tap(hx, hy).await
            }
            async fn long_press(&self, hx: u16, hy: u16, h: f64) -> CoreResult<()> {
                self.inner.long_press(hx, hy, h).await
            }
            async fn drag(
                &self,
                x1: u16,
                y1: u16,
                x2: u16,
                y2: u16,
                d: f64,
                s: usize,
            ) -> CoreResult<()> {
                self.inner.drag(x1, y1, x2, y2, d, s).await
            }
            async fn pinch(
                &self,
                cx: u16,
                cy: u16,
                sc: f64,
                r: f64,
                d: f64,
                s: usize,
            ) -> CoreResult<()> {
                self.inner.pinch(cx, cy, sc, r, d, s).await
            }
            async fn type_text(&self, t: &str, m: &str, c: bool, s: bool) -> CoreResult<String> {
                self.inner.type_text(t, m, c, s).await
            }
            async fn press_key(&self, k: &str, c: usize) -> CoreResult<()> {
                self.inner.press_key(k, c).await
            }
            async fn press_button(&self, b: HardwareButton, d: u64) -> CoreResult<()> {
                self.inner.press_button(b, d).await
            }
            async fn push_file(
                &self,
                l: &Path,
                r: &str,
                d: FileDomain,
                i: Option<&str>,
                t: FileTransport,
            ) -> CoreResult<u64> {
                self.inner.push_file(l, r, d, i, t).await
            }
            async fn pull_file(
                &self,
                r: &str,
                l: &Path,
                o: bool,
                d: FileDomain,
                i: Option<&str>,
                t: FileTransport,
            ) -> CoreResult<u64> {
                self.inner.pull_file(r, l, o, d, i, t).await
            }
            async fn read_ax(
                &self,
                m: Option<Duration>,
                f: bool,
                o: bool,
                r: bool,
            ) -> CoreResult<(u64, AxScreen)> {
                if self.hung_ax.load(Ordering::SeqCst) {
                    return Err(CoreError::coded("AX_TIMEOUT", "foreground app AX hung"));
                }
                self.inner.read_ax(m, f, o, r).await
            }
            async fn syslog_start(
                &self,
                p: Option<u32>,
            ) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.inner.syslog_start(p).await
            }
            async fn syslog_read(
                &self,
                f: &SyslogFilter,
            ) -> CoreResult<Vec<agent_iphone_protocol::SyslogEntry>> {
                self.inner.syslog_read(f).await
            }
            async fn syslog_stop(&self) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.inner.syslog_stop().await
            }
            async fn syslog_status(&self) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.inner.syslog_status().await
            }
            async fn keep_awake_pulse(&self) -> CoreResult<()> {
                self.inner.keep_awake_pulse().await
            }
            async fn sleep_hid_and_display(&self) -> CoreResult<()> {
                self.inner.sleep_hid_and_display().await
            }
            async fn display_status(&self) -> CoreResult<Value> {
                self.inner.display_status().await
            }
            async fn record_start(
                &self,
                o: std::path::PathBuf,
                d: i64,
                r: u16,
                m: Option<f64>,
            ) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.inner.record_start(o, d, r, m).await
            }
            async fn record_stop(&self) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.inner.record_stop().await
            }
            async fn record_status(&self) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.inner.record_status().await
            }
        }

        let tmp = tempfile::tempdir().unwrap();
        let backend = Arc::new(HungAxBackend {
            inner: MockPhoneBackend::default(),
            hung_ax: std::sync::atomic::AtomicBool::new(true),
        });
        let client = PhoneClient::new(
            Arc::clone(&backend) as Arc<dyn PhoneBackend>,
            ControlPolicy::new(true, false),
        )
        .with_runtime_dir(tmp.path().to_path_buf());

        // 1. Standalone non-batch `home` escapes a hung app when `status()` confirms unlocked.
        let escaped = client
            .act(&PhoneAction {
                action: Some("home".into()),
                ..Default::default()
            })
            .await
            .expect("single non-batch home must escape hung AX when unlocked");
        assert_eq!(escaped["ok"], true);
        assert_eq!(escaped["home_escape"], true);

        // 2. When `status()` reports locked, escape is refused with DEVICE_LOCKED.
        *backend.inner.locked.lock().await = Some(true);
        tokio::time::sleep(Duration::from_millis(60)).await;
        let locked_err = client
            .act(&PhoneAction {
                action: Some("home".into()),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(locked_err.code(), "DEVICE_LOCKED");

        // 3. When `status()` cannot confirm lock state (`None`), escape refuses with DEVICE_LOCK_UNKNOWN.
        *backend.inner.locked.lock().await = None;
        tokio::time::sleep(Duration::from_millis(60)).await;
        let unknown_err = client
            .act(&PhoneAction {
                action: Some("home".into()),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(unknown_err.code(), "DEVICE_LOCK_UNKNOWN");

        // 4. Batched `home` NEVER gets the single-Home escape while AX is hung.
        *backend.inner.locked.lock().await = Some(false);
        tokio::time::sleep(Duration::from_millis(60)).await;
        let batch_res = client
            .batch(
                &[serde_json::json!({ "action": "home" })],
                None,
                true,
                false,
                None,
                false,
                false,
                false,
                None,
            )
            .await
            .unwrap();
        assert_eq!(batch_res["ok"], false);
        assert_eq!(
            batch_res["results"][0]["error"]["error"],
            "FOREGROUND_UNREADABLE"
        );
    }

    #[tokio::test]
    async fn observe_single_decode_normalizes_16bit_display_p3_png_and_renders_overlays() {
        struct Png16Backend {
            inner: MockPhoneBackend,
            png16: Vec<u8>,
        }
        #[async_trait::async_trait]
        impl PhoneBackend for Png16Backend {
            fn platform(&self) -> &'static str {
                "ios"
            }
            async fn list_devices(&self) -> CoreResult<Vec<DiscoveredDevice>> {
                self.inner.list_devices().await
            }
            async fn status(&self) -> CoreResult<agent_iphone_protocol::PhysicalDeviceInfo> {
                self.inner.status().await
            }
            async fn screenshot(&self, _jpeg: bool) -> CoreResult<Vec<u8>> {
                Ok(self.png16.clone())
            }
            async fn list_apps(
                &self,
                h: bool,
                i: bool,
                q: Option<&str>,
            ) -> CoreResult<Vec<agent_iphone_protocol::AppInfoEntry>> {
                self.inner.list_apps(h, i, q).await
            }
            async fn launch_app(
                &self,
                b: &str,
                a: &[String],
                k: bool,
                e: Option<&HashMap<String, String>>,
            ) -> CoreResult<u32> {
                self.inner.launch_app(b, a, k, e).await
            }
            async fn terminate_app(&self, b: &str) -> CoreResult<Vec<u32>> {
                self.inner.terminate_app(b).await
            }
            async fn icons(&self) -> CoreResult<Vec<agent_iphone_protocol::IconEntry>> {
                self.inner.icons().await
            }
            async fn rotate(&self, d: &str) -> CoreResult<String> {
                self.inner.rotate(d).await
            }
            async fn tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
                self.inner.tap(hx, hy).await
            }
            async fn double_tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
                self.inner.double_tap(hx, hy).await
            }
            async fn long_press(&self, hx: u16, hy: u16, h: f64) -> CoreResult<()> {
                self.inner.long_press(hx, hy, h).await
            }
            async fn drag(
                &self,
                x1: u16,
                y1: u16,
                x2: u16,
                y2: u16,
                d: f64,
                s: usize,
            ) -> CoreResult<()> {
                self.inner.drag(x1, y1, x2, y2, d, s).await
            }
            async fn pinch(
                &self,
                cx: u16,
                cy: u16,
                sc: f64,
                r: f64,
                d: f64,
                s: usize,
            ) -> CoreResult<()> {
                self.inner.pinch(cx, cy, sc, r, d, s).await
            }
            async fn type_text(&self, t: &str, m: &str, c: bool, s: bool) -> CoreResult<String> {
                self.inner.type_text(t, m, c, s).await
            }
            async fn press_key(&self, k: &str, c: usize) -> CoreResult<()> {
                self.inner.press_key(k, c).await
            }
            async fn press_button(&self, b: HardwareButton, d: u64) -> CoreResult<()> {
                self.inner.press_button(b, d).await
            }
            async fn push_file(
                &self,
                l: &Path,
                r: &str,
                d: FileDomain,
                i: Option<&str>,
                t: FileTransport,
            ) -> CoreResult<u64> {
                self.inner.push_file(l, r, d, i, t).await
            }
            async fn pull_file(
                &self,
                r: &str,
                l: &Path,
                o: bool,
                d: FileDomain,
                i: Option<&str>,
                t: FileTransport,
            ) -> CoreResult<u64> {
                self.inner.pull_file(r, l, o, d, i, t).await
            }
            async fn read_ax(
                &self,
                m: Option<Duration>,
                f: bool,
                o: bool,
                r: bool,
            ) -> CoreResult<(u64, AxScreen)> {
                self.inner.read_ax(m, f, o, r).await
            }
            async fn syslog_start(
                &self,
                p: Option<u32>,
            ) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.inner.syslog_start(p).await
            }
            async fn syslog_read(
                &self,
                f: &SyslogFilter,
            ) -> CoreResult<Vec<agent_iphone_protocol::SyslogEntry>> {
                self.inner.syslog_read(f).await
            }
            async fn syslog_stop(&self) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.inner.syslog_stop().await
            }
            async fn syslog_status(&self) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.inner.syslog_status().await
            }
            async fn keep_awake_pulse(&self) -> CoreResult<()> {
                self.inner.keep_awake_pulse().await
            }
            async fn sleep_hid_and_display(&self) -> CoreResult<()> {
                self.inner.sleep_hid_and_display().await
            }
            async fn display_status(&self) -> CoreResult<Value> {
                self.inner.display_status().await
            }
            async fn record_start(
                &self,
                o: std::path::PathBuf,
                d: i64,
                r: u16,
                m: Option<f64>,
            ) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.inner.record_start(o, d, r, m).await
            }
            async fn record_stop(&self) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.inner.record_stop().await
            }
            async fn record_status(&self) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.inner.record_status().await
            }
        }

        // Synthesize a 16-bit Display P3-like RGB PNG (non-blank gradient).
        let img16 = image::ImageBuffer::from_fn(200, 300, |x, y| {
            image::Rgb([(x * 300) as u16, (y * 200) as u16, ((x + y) * 100) as u16])
        });
        let mut png16 = Vec::new();
        image::DynamicImage::ImageRgb16(img16)
            .write_to(
                &mut std::io::Cursor::new(&mut png16),
                image::ImageFormat::Png,
            )
            .unwrap();

        let tmp = tempfile::tempdir().unwrap();
        let backend = Arc::new(Png16Backend {
            inner: MockPhoneBackend::default(),
            png16,
        });
        let client = PhoneClient::new(
            Arc::clone(&backend) as Arc<dyn PhoneBackend>,
            ControlPolicy::new(false, false),
        )
        .with_runtime_dir(tmp.path().to_path_buf());

        let obs = client
            .observe(&ObserveOptions {
                elements_mode: Some("ax".into()),
                grid: true,
                som: true,
                include_image: true,
                image_format: Some("png".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(obs.ok);
        assert!(obs.inline_image.is_some());
        let saved_bytes = std::fs::read(&obs.screenshot_path).unwrap();
        let decoded = image::load_from_memory(&saved_bytes).unwrap();
        assert!(
            !is_high_bit_depth_image(&decoded),
            "saved screenshot must be normalized to 8-bit"
        );
        assert_eq!((decoded.width(), decoded.height()), (200, 300));
    }

    #[tokio::test]
    async fn launch_app_does_not_stall_when_ax_server_hangs_and_home_allow_while_locked_succeeds() {
        struct HangingAxUnknownLockBackend {
            inner: MockPhoneBackend,
            probe_calls: std::sync::atomic::AtomicUsize,
            read_ax_calls: std::sync::atomic::AtomicUsize,
        }

        #[async_trait::async_trait]
        impl PhoneBackend for HangingAxUnknownLockBackend {
            fn platform(&self) -> &'static str {
                self.inner.platform()
            }
            async fn list_devices(
                &self,
            ) -> CoreResult<Vec<agent_iphone_protocol::DiscoveredDevice>> {
                self.inner.list_devices().await
            }
            async fn status(&self) -> CoreResult<agent_iphone_protocol::PhysicalDeviceInfo> {
                let mut info = self.inner.status().await?;
                info.locked = None;
                Ok(info)
            }
            async fn screenshot(&self, jpeg: bool) -> CoreResult<Vec<u8>> {
                self.inner.screenshot(jpeg).await
            }
            async fn list_apps(
                &self,
                h: bool,
                i: bool,
                q: Option<&str>,
            ) -> CoreResult<Vec<agent_iphone_protocol::AppInfoEntry>> {
                self.inner.list_apps(h, i, q).await
            }
            async fn launch_app(
                &self,
                b: &str,
                a: &[String],
                k: bool,
                e: Option<&std::collections::HashMap<String, String>>,
            ) -> CoreResult<u32> {
                self.inner.launch_app(b, a, k, e).await
            }
            async fn terminate_app(&self, b: &str) -> CoreResult<Vec<u32>> {
                self.inner.terminate_app(b).await
            }
            async fn icons(&self) -> CoreResult<Vec<agent_iphone_protocol::IconEntry>> {
                self.inner.icons().await
            }
            async fn rotate(&self, d: &str) -> CoreResult<String> {
                self.inner.rotate(d).await
            }
            async fn tap(&self, x: u16, y: u16) -> CoreResult<()> {
                self.inner.tap(x, y).await
            }
            async fn double_tap(&self, x: u16, y: u16) -> CoreResult<()> {
                self.inner.double_tap(x, y).await
            }
            async fn long_press(&self, x: u16, y: u16, h: f64) -> CoreResult<()> {
                self.inner.long_press(x, y, h).await
            }
            async fn drag(
                &self,
                x1: u16,
                y1: u16,
                x2: u16,
                y2: u16,
                d: f64,
                s: usize,
            ) -> CoreResult<()> {
                self.inner.drag(x1, y1, x2, y2, d, s).await
            }
            async fn pinch(
                &self,
                cx: u16,
                cy: u16,
                sc: f64,
                r: f64,
                d: f64,
                s: usize,
            ) -> CoreResult<()> {
                self.inner.pinch(cx, cy, sc, r, d, s).await
            }
            async fn type_text(&self, t: &str, m: &str, c: bool, s: bool) -> CoreResult<String> {
                self.inner.type_text(t, m, c, s).await
            }
            async fn press_key(&self, k: &str, c: usize) -> CoreResult<()> {
                self.inner.press_key(k, c).await
            }
            async fn press_button(
                &self,
                b: agent_iphone_protocol::HardwareButton,
                h: u64,
            ) -> CoreResult<()> {
                self.inner.press_button(b, h).await
            }
            async fn read_ax(
                &self,
                _m: Option<Duration>,
                _f: bool,
                _o: bool,
                _r: bool,
            ) -> CoreResult<(u64, AxScreen)> {
                self.read_ax_calls
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                tokio::time::sleep(Duration::from_secs(30)).await;
                Err(CoreError::Protocol(
                    agent_iphone_protocol::ProtocolError::AxTimeout("hung".into()),
                ))
            }
            async fn probe_ax_fast(
                &self,
                _max_age: Option<Duration>,
                _timeout: Duration,
            ) -> CoreResult<(u64, AxScreen)> {
                self.probe_calls
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Err(CoreError::Protocol(
                    agent_iphone_protocol::ProtocolError::AxTimeout("ax cooldown".into()),
                ))
            }
            async fn push_file(
                &self,
                l: &std::path::Path,
                r: &str,
                d: agent_iphone_protocol::FileDomain,
                i: Option<&str>,
                t: agent_iphone_protocol::FileTransport,
            ) -> CoreResult<u64> {
                self.inner.push_file(l, r, d, i, t).await
            }
            async fn pull_file(
                &self,
                r: &str,
                l: &std::path::Path,
                o: bool,
                d: agent_iphone_protocol::FileDomain,
                i: Option<&str>,
                t: agent_iphone_protocol::FileTransport,
            ) -> CoreResult<u64> {
                self.inner.pull_file(r, l, o, d, i, t).await
            }
            async fn syslog_start(
                &self,
                p: Option<u32>,
            ) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.inner.syslog_start(p).await
            }
            async fn syslog_read(
                &self,
                f: &agent_iphone_protocol::SyslogFilter,
            ) -> CoreResult<Vec<agent_iphone_protocol::SyslogEntry>> {
                self.inner.syslog_read(f).await
            }
            async fn syslog_stop(&self) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.inner.syslog_stop().await
            }
            async fn syslog_status(&self) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.inner.syslog_status().await
            }
            async fn keep_awake_pulse(&self) -> CoreResult<()> {
                self.inner.keep_awake_pulse().await
            }
            async fn sleep_hid_and_display(&self) -> CoreResult<()> {
                self.inner.sleep_hid_and_display().await
            }
            async fn display_status(&self) -> CoreResult<Value> {
                self.inner.display_status().await
            }
            async fn record_start(
                &self,
                o: std::path::PathBuf,
                d: i64,
                r: u16,
                m: Option<f64>,
            ) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.inner.record_start(o, d, r, m).await
            }
            async fn record_stop(&self) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.inner.record_stop().await
            }
            async fn record_status(&self) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.inner.record_status().await
            }
        }

        let tmp = tempfile::tempdir().unwrap();
        let backend = Arc::new(HangingAxUnknownLockBackend {
            inner: MockPhoneBackend::default(),
            probe_calls: std::sync::atomic::AtomicUsize::new(0),
            read_ax_calls: std::sync::atomic::AtomicUsize::new(0),
        });
        let client = PhoneClient::new(
            Arc::clone(&backend) as Arc<dyn PhoneBackend>,
            ControlPolicy::new(true, false),
        )
        .with_runtime_dir(tmp.path().to_path_buf());

        let t0 = Instant::now();
        let res = client
            .act(&PhoneAction {
                action: Some("launch_app".into()),
                bundle_id: Some("com.apple.calculator".into()),
                ..Default::default()
            })
            .await
            .expect("launch_app should succeed promptly even when AX is unhealthy");
        assert!(res["ok"].as_bool().unwrap_or(false));
        assert!(
            t0.elapsed() < Duration::from_secs(2),
            "launch_app stalled for {:?}",
            t0.elapsed()
        );
        assert_eq!(
            backend
                .read_ax_calls
                .load(std::sync::atomic::Ordering::SeqCst),
            0,
            "hot-path guards must use probe_ax_fast instead of unbounded read_ax"
        );
        assert!(
            backend
                .probe_calls
                .load(std::sync::atomic::Ordering::SeqCst)
                >= 2
        );

        tokio::time::sleep(Duration::from_millis(60)).await;
        let home_res = client
            .act(&PhoneAction {
                action: Some("home".into()),
                allow_while_locked: true,
                ..Default::default()
            })
            .await
            .expect("home with allow_while_locked=true should succeed when lock state is unknown");
        assert!(home_res["ok"].as_bool().unwrap_or(false));
    }

    #[tokio::test]
    async fn daemon_script_clamps_allow_control_and_landscape_tap_rotates_hid() {
        let tmp = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        let daemon_client = PhoneClient::new(
            Arc::clone(&backend) as Arc<dyn PhoneBackend>,
            ControlPolicy::new(true, false),
        )
        .with_runtime_dir(tmp.path().to_path_buf());

        // 1. Read-only `script` routed to a control-enabled daemon MUST succeed for reads
        //    and reject mutations (`CONTROL_DISABLED`) via monotonic `allow_control` clamping.
        let ro_read = daemon_client
            .dispatch_ipc_method(
                "script",
                serde_json::json!({
                    "code": "phone.status().product_type",
                    "allow_control": false
                }),
            )
            .await
            .expect("read-only script read should succeed through daemon");
        assert_eq!(ro_read["ok"], Value::Bool(true));

        let ro_mutate_err = daemon_client
            .dispatch_ipc_method(
                "script",
                serde_json::json!({
                    "code": "phone.home()",
                    "allow_control": false
                }),
            )
            .await
            .expect_err("clamped read-only script must reject phone.home()");
        assert!(
            ro_mutate_err.to_string().contains("CONTROL_DISABLED"),
            "expected CONTROL_DISABLED from clamped read-only script, got {ro_mutate_err:?}"
        );

        let ro_daemon = PhoneClient::with_allow_control_clamped(&daemon_client, false);
        let ro_escalate_err = ro_daemon
            .dispatch_ipc_method(
                "script",
                serde_json::json!({
                    "code": "phone.home()",
                    "allow_control": true
                }),
            )
            .await
            .expect_err("read-only daemon must never allow request allow_control=true escalation");
        assert!(
            ro_escalate_err.to_string().contains("CONTROL_DISABLED"),
            "expected CONTROL_DISABLED when read-only daemon rejects escalation, got {ro_escalate_err:?}"
        );

        // 2. Landscape-left geometry (2360x1640) must rotate tap pixel coordinates into physical
        //    portrait HID coordinates `(1 - sy, sx)`.
        {
            let mut st = daemon_client.state.lock().await;
            st.last_geometry =
                Some(ScreenGeometry::new(2360, 1640, "landscape_left", 2.0).unwrap());
        }
        let tap_res = daemon_client
            .act(&PhoneAction {
                action: Some("tap".into()),
                x: Some(1736.0),
                y: Some(1017.0),
                coord_space: Some("pixel".into()),
                ..Default::default()
            })
            .await
            .expect("landscape tap should succeed");
        let hid = tap_res["hid"].as_array().expect("hid array");
        let hx = hid[0].as_u64().unwrap() as u16;
        let hy = hid[1].as_u64().unwrap() as u16;
        // Expected rotated HID for (1736/2359, 1017/1639) under landscape_left: ~(24871, 48228)
        assert!(
            (i32::from(hx) - 24871).abs() <= 50 && (i32::from(hy) - 48228).abs() <= 50,
            "expected landscape_left rotated HID ~(24871, 48228), got ({hx}, {hy})"
        );

        // 3. Heavy Wi-Fi RPCs (`observe`, `crashes`, `qa`) get >= 75s client IPC timeout.
        assert!(
            crate::ipc::recommended_ipc_timeout("observe", &serde_json::json!({}))
                >= Duration::from_secs(75)
        );
        assert!(
            crate::ipc::recommended_ipc_timeout("crashes", &serde_json::json!({}))
                >= Duration::from_secs(75)
        );
    }

    #[tokio::test]
    async fn status_preserves_landscape_geometry_and_crashes_filtered_forwards_limit() {
        struct CrashCaptureBackend {
            inner: MockPhoneBackend,
            seen_limit: std::sync::Mutex<Option<usize>>,
            seen_process: std::sync::Mutex<Option<String>>,
            seen_retired: std::sync::Mutex<Option<bool>>,
        }

        #[async_trait::async_trait]
        impl PhoneBackend for CrashCaptureBackend {
            fn platform(&self) -> &'static str {
                self.inner.platform()
            }
            fn is_mock(&self) -> bool {
                true
            }
            async fn list_devices(
                &self,
            ) -> CoreResult<Vec<agent_iphone_protocol::DiscoveredDevice>> {
                self.inner.list_devices().await
            }
            async fn status(&self) -> CoreResult<agent_iphone_protocol::PhysicalDeviceInfo> {
                self.inner.status().await
            }
            async fn screenshot(&self, jpeg: bool) -> CoreResult<Vec<u8>> {
                self.inner.screenshot(jpeg).await
            }
            async fn list_apps(
                &self,
                h: bool,
                i: bool,
                q: Option<&str>,
            ) -> CoreResult<Vec<agent_iphone_protocol::AppInfoEntry>> {
                self.inner.list_apps(h, i, q).await
            }
            async fn launch_app(
                &self,
                b: &str,
                a: &[String],
                k: bool,
                e: Option<&std::collections::HashMap<String, String>>,
            ) -> CoreResult<u32> {
                self.inner.launch_app(b, a, k, e).await
            }
            async fn terminate_app(&self, b: &str) -> CoreResult<Vec<u32>> {
                self.inner.terminate_app(b).await
            }
            async fn icons(&self) -> CoreResult<Vec<agent_iphone_protocol::IconEntry>> {
                self.inner.icons().await
            }
            async fn rotate(&self, d: &str) -> CoreResult<String> {
                self.inner.rotate(d).await
            }
            async fn tap(&self, x: u16, y: u16) -> CoreResult<()> {
                self.inner.tap(x, y).await
            }
            async fn double_tap(&self, x: u16, y: u16) -> CoreResult<()> {
                self.inner.double_tap(x, y).await
            }
            async fn long_press(&self, x: u16, y: u16, h: f64) -> CoreResult<()> {
                self.inner.long_press(x, y, h).await
            }
            async fn drag(
                &self,
                x1: u16,
                y1: u16,
                x2: u16,
                y2: u16,
                d: f64,
                s: usize,
            ) -> CoreResult<()> {
                self.inner.drag(x1, y1, x2, y2, d, s).await
            }
            async fn pinch(
                &self,
                cx: u16,
                cy: u16,
                sc: f64,
                r: f64,
                d: f64,
                s: usize,
            ) -> CoreResult<()> {
                self.inner.pinch(cx, cy, sc, r, d, s).await
            }
            async fn type_text(&self, t: &str, m: &str, c: bool, s: bool) -> CoreResult<String> {
                self.inner.type_text(t, m, c, s).await
            }
            async fn press_key(&self, k: &str, c: usize) -> CoreResult<()> {
                self.inner.press_key(k, c).await
            }
            async fn press_button(
                &self,
                b: agent_iphone_protocol::HardwareButton,
                h: u64,
            ) -> CoreResult<()> {
                self.inner.press_button(b, h).await
            }
            async fn read_ax(
                &self,
                m: Option<Duration>,
                f: bool,
                o: bool,
                r: bool,
            ) -> CoreResult<(u64, AxScreen)> {
                self.inner.read_ax(m, f, o, r).await
            }
            async fn push_file(
                &self,
                l: &std::path::Path,
                r: &str,
                d: agent_iphone_protocol::FileDomain,
                i: Option<&str>,
                t: agent_iphone_protocol::FileTransport,
            ) -> CoreResult<u64> {
                self.inner.push_file(l, r, d, i, t).await
            }
            async fn pull_file(
                &self,
                r: &str,
                l: &std::path::Path,
                o: bool,
                d: agent_iphone_protocol::FileDomain,
                i: Option<&str>,
                t: agent_iphone_protocol::FileTransport,
            ) -> CoreResult<u64> {
                self.inner.pull_file(r, l, o, d, i, t).await
            }
            async fn syslog_start(
                &self,
                p: Option<u32>,
            ) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.inner.syslog_start(p).await
            }
            async fn syslog_read(
                &self,
                f: &agent_iphone_protocol::SyslogFilter,
            ) -> CoreResult<Vec<agent_iphone_protocol::SyslogEntry>> {
                self.inner.syslog_read(f).await
            }
            async fn syslog_stop(&self) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.inner.syslog_stop().await
            }
            async fn syslog_status(&self) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.inner.syslog_status().await
            }
            async fn keep_awake_pulse(&self) -> CoreResult<()> {
                self.inner.keep_awake_pulse().await
            }
            async fn sleep_hid_and_display(&self) -> CoreResult<()> {
                self.inner.sleep_hid_and_display().await
            }
            async fn display_status(&self) -> CoreResult<Value> {
                self.inner.display_status().await
            }
            async fn record_start(
                &self,
                o: std::path::PathBuf,
                d: i64,
                r: u16,
                m: Option<f64>,
            ) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.inner.record_start(o, d, r, m).await
            }
            async fn record_stop(&self) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.inner.record_stop().await
            }
            async fn record_status(&self) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.inner.record_status().await
            }
            async fn crashes_filtered(
                &self,
                _udid: Option<&str>,
                limit: usize,
                process: Option<&str>,
                include_retired: bool,
            ) -> CoreResult<Value> {
                *self.seen_limit.lock().unwrap() = Some(limit);
                *self.seen_process.lock().unwrap() = process.map(ToOwned::to_owned);
                *self.seen_retired.lock().unwrap() = Some(include_retired);
                Ok(serde_json::json!({
                    "ok": true,
                    "source": "capture_mock",
                    "count": 0,
                    "limit": limit,
                    "reports": [],
                }))
            }
        }

        let tmp = tempfile::tempdir().unwrap();
        let backend = Arc::new(CrashCaptureBackend {
            inner: MockPhoneBackend::default(),
            seen_limit: std::sync::Mutex::new(None),
            seen_process: std::sync::Mutex::new(None),
            seen_retired: std::sync::Mutex::new(None),
        });
        let client = PhoneClient::new(
            Arc::clone(&backend) as Arc<dyn PhoneBackend>,
            ControlPolicy::new(true, false),
        )
        .with_runtime_dir(tmp.path().to_path_buf());

        // 1. Seed landscape_left geometry (e.g. from observe()), then call status() whose
        //    hardware panel dimensions are portrait; status() MUST NOT clobber last_geometry.
        {
            let mut st = client.state.lock().await;
            st.last_geometry =
                Some(ScreenGeometry::new(2360, 1640, "landscape_left", 2.0).unwrap());
        }
        let _ = client.status().await.expect("status should succeed");
        let geom = client
            .state
            .lock()
            .await
            .last_geometry
            .clone()
            .expect("last_geometry must remain set");
        assert_eq!(geom.width, 2360);
        assert_eq!(geom.height, 1640);
        assert_eq!(geom.orientation, "landscape_left");

        // 2. crashes_filtered(limit=5, process=None, include_retired=false) must pass exact
        //    limit=5 down to backend.crashes_filtered without inflating to 200.
        let _ = client
            .crashes_filtered(5, Some("Calculator"), false)
            .await
            .expect("crashes_filtered should succeed");
        assert_eq!(*backend.seen_limit.lock().unwrap(), Some(5));
        assert_eq!(
            backend.seen_process.lock().unwrap().as_deref(),
            Some("Calculator")
        );
        assert_eq!(*backend.seen_retired.lock().unwrap(), Some(false));
    }

    #[tokio::test]
    async fn ax_unavailable_falls_back_to_vision_and_reuse_observation_keeps_cache() {
        use agent_iphone_vision::{Bounds, ObservationGeometry, ObservationRecord, UiElement};

        struct AxTimeoutBackend {
            inner: MockPhoneBackend,
            taps: std::sync::Mutex<Vec<(u16, u16)>>,
        }

        #[async_trait::async_trait]
        impl PhoneBackend for AxTimeoutBackend {
            fn platform(&self) -> &'static str {
                self.inner.platform()
            }
            fn is_mock(&self) -> bool {
                true
            }
            async fn list_devices(
                &self,
            ) -> CoreResult<Vec<agent_iphone_protocol::DiscoveredDevice>> {
                self.inner.list_devices().await
            }
            async fn status(&self) -> CoreResult<agent_iphone_protocol::PhysicalDeviceInfo> {
                self.inner.status().await
            }
            async fn screenshot(&self, jpeg: bool) -> CoreResult<Vec<u8>> {
                self.inner.screenshot(jpeg).await
            }
            async fn list_apps(
                &self,
                h: bool,
                i: bool,
                q: Option<&str>,
            ) -> CoreResult<Vec<agent_iphone_protocol::AppInfoEntry>> {
                self.inner.list_apps(h, i, q).await
            }
            async fn launch_app(
                &self,
                b: &str,
                a: &[String],
                k: bool,
                e: Option<&std::collections::HashMap<String, String>>,
            ) -> CoreResult<u32> {
                self.inner.launch_app(b, a, k, e).await
            }
            async fn terminate_app(&self, b: &str) -> CoreResult<Vec<u32>> {
                self.inner.terminate_app(b).await
            }
            async fn icons(&self) -> CoreResult<Vec<agent_iphone_protocol::IconEntry>> {
                self.inner.icons().await
            }
            async fn rotate(&self, d: &str) -> CoreResult<String> {
                self.inner.rotate(d).await
            }
            async fn tap(&self, x: u16, y: u16) -> CoreResult<()> {
                self.taps.lock().unwrap().push((x, y));
                self.inner.tap(x, y).await
            }
            async fn tap_with_hold(&self, x: u16, y: u16, hold_secs: f64) -> CoreResult<()> {
                self.taps.lock().unwrap().push((x, y));
                self.inner.tap_with_hold(x, y, hold_secs).await
            }
            async fn double_tap(&self, x: u16, y: u16) -> CoreResult<()> {
                self.inner.double_tap(x, y).await
            }
            async fn long_press(&self, x: u16, y: u16, h: f64) -> CoreResult<()> {
                self.inner.long_press(x, y, h).await
            }
            async fn drag(
                &self,
                x1: u16,
                y1: u16,
                x2: u16,
                y2: u16,
                d: f64,
                s: usize,
            ) -> CoreResult<()> {
                self.inner.drag(x1, y1, x2, y2, d, s).await
            }
            async fn pinch(
                &self,
                cx: u16,
                cy: u16,
                sc: f64,
                r: f64,
                d: f64,
                s: usize,
            ) -> CoreResult<()> {
                self.inner.pinch(cx, cy, sc, r, d, s).await
            }
            async fn type_text(&self, t: &str, m: &str, c: bool, s: bool) -> CoreResult<String> {
                self.inner.type_text(t, m, c, s).await
            }
            async fn press_key(&self, k: &str, c: usize) -> CoreResult<()> {
                self.inner.press_key(k, c).await
            }
            async fn press_button(
                &self,
                b: agent_iphone_protocol::HardwareButton,
                h: u64,
            ) -> CoreResult<()> {
                self.inner.press_button(b, h).await
            }
            async fn read_ax(
                &self,
                _max_age: Option<Duration>,
                _full: bool,
                _include_offscreen: bool,
                _raw: bool,
            ) -> CoreResult<(u64, AxScreen)> {
                Err(CoreError::Protocol(
                    agent_iphone_protocol::ProtocolError::AxTimeout("AX cooldown".into()),
                ))
            }
            async fn probe_ax_fast(
                &self,
                _max_age: Option<Duration>,
                _timeout: Duration,
            ) -> CoreResult<(u64, AxScreen)> {
                Err(CoreError::Protocol(
                    agent_iphone_protocol::ProtocolError::AxTimeout("AX cooldown".into()),
                ))
            }
            async fn push_file(
                &self,
                l: &std::path::Path,
                r: &str,
                d: agent_iphone_protocol::FileDomain,
                i: Option<&str>,
                t: agent_iphone_protocol::FileTransport,
            ) -> CoreResult<u64> {
                self.inner.push_file(l, r, d, i, t).await
            }
            async fn pull_file(
                &self,
                r: &str,
                l: &std::path::Path,
                o: bool,
                d: agent_iphone_protocol::FileDomain,
                i: Option<&str>,
                t: agent_iphone_protocol::FileTransport,
            ) -> CoreResult<u64> {
                self.inner.pull_file(r, l, o, d, i, t).await
            }
            async fn syslog_start(
                &self,
                p: Option<u32>,
            ) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.inner.syslog_start(p).await
            }
            async fn syslog_read(
                &self,
                f: &agent_iphone_protocol::SyslogFilter,
            ) -> CoreResult<Vec<agent_iphone_protocol::SyslogEntry>> {
                self.inner.syslog_read(f).await
            }
            async fn syslog_stop(&self) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.inner.syslog_stop().await
            }
            async fn syslog_status(&self) -> CoreResult<agent_iphone_protocol::SyslogStatus> {
                self.inner.syslog_status().await
            }
            async fn keep_awake_pulse(&self) -> CoreResult<()> {
                self.inner.keep_awake_pulse().await
            }
            async fn sleep_hid_and_display(&self) -> CoreResult<()> {
                self.inner.sleep_hid_and_display().await
            }
            async fn display_status(&self) -> CoreResult<Value> {
                self.inner.display_status().await
            }
            async fn record_start(
                &self,
                o: std::path::PathBuf,
                d: i64,
                r: u16,
                m: Option<f64>,
            ) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.inner.record_start(o, d, r, m).await
            }
            async fn record_stop(&self) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.inner.record_stop().await
            }
            async fn record_status(&self) -> CoreResult<agent_iphone_protocol::RecordingStatus> {
                self.inner.record_status().await
            }
        }

        let tmp = tempfile::tempdir().unwrap();
        let backend = Arc::new(AxTimeoutBackend {
            inner: MockPhoneBackend::default(),
            taps: std::sync::Mutex::new(Vec::new()),
        });
        let client = PhoneClient::new(
            Arc::clone(&backend) as Arc<dyn PhoneBackend>,
            ControlPolicy::new(true, false),
        )
        .with_runtime_dir(tmp.path().to_path_buf());

        // 1. read() and ax_walk() fail fast with AX_UNAVAILABLE + actionable hint.
        let read_err = client
            .read(false, false, false, false, None)
            .await
            .unwrap_err();
        assert_eq!(read_err.code(), "AX_UNAVAILABLE");
        let ax_err = client.ax_walk(Some(10)).await.unwrap_err();
        assert_eq!(ax_err.code(), "AX_UNAVAILABLE");

        // 2. Seed a landscape_left cached observation with calculator buttons `@e1` ("7") and `@e2` ("8").
        let seeded = ObservationRecord {
            observation_id: "obs_calc_v046".to_string(),
            image_sha256: "deadbeef".to_string(),
            screenshot_path: String::new(),
            geometry: ObservationGeometry {
                width: 2360,
                height: 1640,
                source_width: 2360,
                source_height: 1640,
                orientation: "landscape_left".to_string(),
            },
            capture_method: "display".to_string(),
            captured_at: "2026-12-21T00:00:00Z".to_string(),
            elements: vec![
                UiElement::new(
                    "@e1",
                    "7",
                    Bounds {
                        x: 500,
                        y: 600,
                        width: 120,
                        height: 120,
                    },
                    "text",
                    Some(0.99),
                    "vision_ocr",
                ),
                UiElement::new(
                    "@e2",
                    "8",
                    Bounds {
                        x: 700,
                        y: 600,
                        width: 120,
                        height: 120,
                    },
                    "text",
                    Some(0.99),
                    "vision_ocr",
                ),
            ],
        };
        {
            let mut st = client.state.lock().await;
            st.last_observation = Some(seeded);
        }

        // 3. tap by selector ("7") falls back to Vision/OCR when AX times out and rotates
        //    landscape_left pixel center (560, 660) -> HID coordinates.
        let res = client
            .act(&PhoneAction {
                action: Some("tap".into()),
                selector: Some(serde_json::json!("7")),
                reuse_observation: true,
                ..Default::default()
            })
            .await
            .expect("selector tap must succeed via vision fallback");
        assert_eq!(res["ok"], true);
        // Because reuse_observation=true (and observation_id is None), last_observation stays alive.
        assert!(
            client.state.lock().await.last_observation.is_some(),
            "reuse_observation must preserve cached observation"
        );

        // 4. Subsequent @e2 tap hits cached observation directly, and without reuse_observation
        //    it invalidates last_observation as before.
        tokio::time::sleep(Duration::from_millis(60)).await;
        let res2 = client
            .act(&PhoneAction {
                action: Some("tap".into()),
                element_ref: Some("@e2".into()),
                ..Default::default()
            })
            .await
            .expect("@e2 tap must succeed from preserved observation");
        assert_eq!(res2["ok"], true);
        assert!(
            client.state.lock().await.last_observation.is_none(),
            "default tap without reuse_observation must invalidate cached observation"
        );
        assert_eq!(backend.taps.lock().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn observe_jpg_output_encodes_real_jpeg_and_none_mode_uses_fast_ihdr_path() {
        let tmp = tempfile::tempdir().unwrap();
        let client = PhoneClient::mock(false, false).with_runtime_dir(tmp.path().to_path_buf());

        // 1. `.jpg` output must actually write JPEG bytes (`0xFF 0xD8`), not raw PNG bytes.
        let obs_jpg = client
            .observe(&ObserveOptions {
                elements_mode: Some("none".into()),
                output_path: Some("shot.jpg".into()),
                include_image: false,
                ..ObserveOptions::default()
            })
            .await
            .expect("observe shot.jpg should succeed");
        let jpg_bytes = std::fs::read(&obs_jpg.screenshot_path).unwrap();
        assert!(
            jpg_bytes.starts_with(&[0xFF, 0xD8]),
            "expected JPEG magic bytes in shot.jpg, got {:?}",
            &jpg_bytes[..jpg_bytes.len().min(8)]
        );

        // 2. `.png` output with ElementsMode::None + include_image:false takes the fast IHDR path.
        let obs_png = client
            .observe(&ObserveOptions {
                elements_mode: Some("none".into()),
                output_path: Some("shot.png".into()),
                include_image: false,
                ..ObserveOptions::default()
            })
            .await
            .expect("observe shot.png should succeed");
        let png_bytes = std::fs::read(&obs_png.screenshot_path).unwrap();
        assert!(png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert_eq!(
            parse_8bit_png_ihdr(&png_bytes),
            Some((obs_png.geometry.width, obs_png.geometry.height))
        );
    }

    #[tokio::test]
    async fn stroke_action_maps_pair_and_object_waypoints_and_rejects_under_two_points() {
        let tmp = tempfile::tempdir().unwrap();
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = PhoneClient::new(Arc::new(MockPhoneBackend::default()), policy)
            .with_runtime_dir(tmp.path().to_path_buf());
        let ok = client
            .act(&PhoneAction {
                action: Some("stroke".into()),
                points: Some(vec![
                    StrokePoint::Pair([100.0, 200.0]),
                    StrokePoint::Obj { x: 300.0, y: 400.0 },
                    StrokePoint::Pair([500.0, 200.0]),
                ]),
                duration: Some(0.4),
                steps: Some(45),
                ..Default::default()
            })
            .await
            .expect("stroke with 3 waypoints should succeed");
        assert_eq!(ok["ok"], true);
        assert_eq!(ok["point_count"], 3);
        assert!(ok["hid_from"].is_array());
        assert!(ok["hid_to"].is_array());

        let err = client
            .act(&PhoneAction {
                action: Some("stroke".into()),
                points: Some(vec![StrokePoint::Pair([100.0, 200.0])]),
                ..Default::default()
            })
            .await
            .expect_err("stroke with <2 points must fail");
        assert_eq!(err.code(), "INVALID_PARAMS");
    }

    #[test]
    fn recording_rotation_maps_device_orientations_to_tkhd_angles() {
        assert_eq!(
            PhoneClient::recording_rotation_for_orientation("portrait"),
            0
        );
        assert_eq!(
            PhoneClient::recording_rotation_for_orientation("landscape_left"),
            270
        );
        assert_eq!(
            PhoneClient::recording_rotation_for_orientation("landscape_right"),
            90
        );
        assert_eq!(
            PhoneClient::recording_rotation_for_orientation("portrait_upside_down"),
            180
        );
    }

    #[tokio::test]
    async fn strokes_and_svg_path_actions_batch_subpaths_cleanly() {
        let tmp = tempfile::tempdir().unwrap();
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = PhoneClient::new(Arc::new(MockPhoneBackend::default()), policy)
            .with_runtime_dir(tmp.path().to_path_buf());

        let batch = client
            .act(&PhoneAction {
                action: Some("strokes".into()),
                strokes: Some(vec![
                    StrokeSpec::Tap {
                        tap: StrokePoint::Pair([920.0, 1510.0]),
                        hold_ms: Some(40),
                        after_ms: Some(45),
                    },
                    StrokeSpec::Sleep { sleep_ms: 50 },
                    StrokeSpec::Dot {
                        dot: StrokePoint::Pair([150.0, 150.0]),
                        radius: Some(5.0),
                        duration: Some(0.14),
                        after_ms: None,
                    },
                    StrokeSpec::Points(vec![
                        StrokePoint::Pair([100.0, 100.0]),
                        StrokePoint::Pair([200.0, 100.0]),
                    ]),
                    StrokeSpec::Detailed {
                        points: vec![
                            StrokePoint::Obj { x: 200.0, y: 100.0 },
                            StrokePoint::Obj { x: 200.0, y: 200.0 },
                            StrokePoint::Obj { x: 100.0, y: 200.0 },
                        ],
                        duration: Some(0.25),
                        steps: Some(24),
                        after_ms: Some(30),
                    },
                ]),
                gap_ms: Some(15),
                ..Default::default()
            })
            .await
            .expect("strokes batch should succeed");
        assert_eq!(batch["ok"], true);
        assert_eq!(batch["stroke_count"], 5);
        assert_eq!(batch["tap_count"], 1);
        assert_eq!(batch["dot_count"], 1);
        assert!(batch["total_points"].as_u64().unwrap_or(0) >= 25);
        assert!(batch["total_frames"].as_u64().unwrap_or(0) >= 40);
        assert_eq!(batch["gap_ms"], 15);

        let svg = client
            .act(&PhoneAction {
                action: Some("svg_path".into()),
                svg_path: Some("M0 0 L24 0 L24 24 Z M4 12 C8 4 16 20 20 12".into()),
                x: Some(300.0),
                y: Some(300.0),
                width: Some(400.0),
                height: Some(400.0),
                duration: Some(0.8),
                gap_ms: Some(20),
                ..Default::default()
            })
            .await
            .expect("svg_path should flatten and draw");
        assert_eq!(svg["ok"], true);
        assert_eq!(svg["stroke_count"], 2);
        assert!(svg["total_points"].as_u64().unwrap_or(0) >= 12);
    }

    #[tokio::test]
    async fn practical_v0419_clipboard_app_name_alert_ax_action_and_lock_hint() {
        let tmp = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = PhoneClient::new(Arc::clone(&backend) as Arc<dyn PhoneBackend>, policy)
            .with_runtime_dir(tmp.path().to_path_buf());

        // 1. Clipboard text & PNG image round-trip + read-only enforcement
        let set_txt = client
            .clipboard_set(Some("안녕 아이폰!"), None, None)
            .await
            .unwrap();
        assert_eq!(set_txt["ok"], true);
        assert_eq!(set_txt["kind"], "text");

        let ro_client = PhoneClient::new(
            Arc::clone(&backend) as Arc<dyn PhoneBackend>,
            ControlPolicy::new(false, false),
        )
        .with_runtime_dir(tmp.path().to_path_buf());
        let got_txt = ro_client.clipboard_get().await.unwrap();
        assert_eq!(got_txt["text"], "안녕 아이폰!");
        assert_eq!(got_txt["has_text"], true);
        let ro_err = ro_client
            .clipboard_set(Some("blocked"), None, None)
            .await
            .unwrap_err();
        assert_eq!(ro_err.code(), "CONTROL_DISABLED");

        let img_file = tmp.path().join("sample.png");
        std::fs::write(
            &img_file,
            [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 0],
        )
        .unwrap();
        let set_img = client
            .clipboard_set(None, Some(&img_file), None)
            .await
            .unwrap();
        assert_eq!(set_img["ok"], true);
        assert_eq!(set_img["kind"], "image");
        let got_img = ro_client.clipboard_get().await.unwrap();
        assert_eq!(got_img["has_image"], true);
        assert_eq!(got_img["image_uti"], "public.png");

        // 2. App launch & terminate by human display name ("Settings" -> com.apple.Preferences)
        let launch_res = client
            .act(&PhoneAction {
                action: Some("launch_app".into()),
                bundle_id: Some("Settings".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(launch_res["bundle_id"], "com.apple.Preferences");
        assert_eq!(launch_res["resolved_from_name"], "Settings");
        assert_eq!(launch_res["resolved_app_name"], "Settings");

        let missing_err = client
            .act(&PhoneAction {
                action: Some("launch_app".into()),
                bundle_id: Some("NoSuchAppNameAnywhere".into()),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(missing_err.code(), "APP_NOT_FOUND");

        // 3. Active alert surfacing in read_with_fallback + safe handle_alert & destructive block
        {
            let mut scr = backend.ax_screen.lock().await;
            scr.apps.push(agent_iphone_protocol::AxAppInfo {
                name: Some("SpringBoard".into()),
                pid: 99,
                bundle_id: Some("com.apple.springboard".into()),
            });
            scr.elements.push(AxElement {
                id: "al-title".into(),
                role: "static_text".into(),
                label: Some("Delete Account?".into()),
                value: None,
                identifier: None,
                hint: None,
                frame: Some(agent_iphone_protocol::AxRect {
                    x: 40.0,
                    y: 320.0,
                    w: 313.0,
                    h: 30.0,
                }),
                traits: vec!["header".into()],
                enabled: true,
                selected: false,
                focused: false,
                parent: None,
                depth: 1,
                pid: 99,
                app_pid: Some(99),
                on_screen: true,
                raw: None,
                key: None,
            });
            scr.elements.push(AxElement {
                id: "al-cancel".into(),
                role: "button".into(),
                label: Some("취소".into()),
                value: None,
                identifier: None,
                hint: None,
                frame: Some(agent_iphone_protocol::AxRect {
                    x: 40.0,
                    y: 420.0,
                    w: 150.0,
                    h: 44.0,
                }),
                traits: vec!["button".into()],
                enabled: true,
                selected: false,
                focused: false,
                parent: None,
                depth: 1,
                pid: 99,
                app_pid: Some(99),
                on_screen: true,
                raw: None,
                key: None,
            });
            scr.elements.push(AxElement {
                id: "al-del".into(),
                role: "button".into(),
                label: Some("삭제".into()),
                value: None,
                identifier: None,
                hint: None,
                frame: Some(agent_iphone_protocol::AxRect {
                    x: 203.0,
                    y: 420.0,
                    w: 150.0,
                    h: 44.0,
                }),
                traits: vec!["button".into()],
                enabled: true,
                selected: false,
                focused: false,
                parent: None,
                depth: 1,
                pid: 99,
                app_pid: Some(99),
                on_screen: true,
                raw: None,
                key: None,
            });
            scr.element_count = scr.elements.len();
        }
        let read_val = client
            .read_with_fallback(false, false, false, false, Some(0), None)
            .await
            .unwrap();
        assert_eq!(read_val["active_alert"]["is_system_alert"], true);

        let dest_err = client
            .act(&PhoneAction {
                action: Some("handle_alert".into()),
                label: Some("삭제".into()),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(dest_err.code(), "RISKY_ACTION_BLOCKED");

        let dismiss_res = client
            .act(&PhoneAction {
                action: Some("handle_alert".into()),
                prefer: Some("cancel".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(dismiss_res["ok"], true);
        assert_eq!(dismiss_res["tapped_button"]["label"], "취소");

        // 4. Native AX action end-to-end
        let ax_res = client
            .act(&PhoneAction {
                action: Some("ax_action".into()),
                selector: Some(serde_json::json!("Wi-Fi")),
                ax_action: Some("activate".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(ax_res["ok"], true);
        assert!(
            ax_res["target_label"]
                .as_str()
                .unwrap_or("")
                .contains("Wi-Fi")
        );

        // 5. Enriched CONTROL_LOCKED error carries remaining_s + hint
        let lock = ControlLock::in_dir(tmp.path().to_path_buf());
        lock.change(
            "acquire",
            Some("other-session"),
            Some("other-agent"),
            Some("sidestore"),
            Some(60),
        )
        .unwrap();
        let locked_err = lock.check_admitted(Some("my-session")).unwrap_err();
        assert_eq!(locked_err.code(), "CONTROL_LOCKED");
        let env = locked_err.to_json_envelope();
        assert!(env["details"]["remaining_s"].as_f64().unwrap_or(0.0) > 0.0);
        assert!(
            env["hint"]
                .as_str()
                .unwrap_or("")
                .contains("agent-iphone lock wait --auto-acquire")
        );
    }
}

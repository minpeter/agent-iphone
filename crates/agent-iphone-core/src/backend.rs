//! Platform-neutral `PhoneBackend` trait, iOS CoreDevice implementation, and Mock backend.
//!
//! All iOS wire details live in `agent_iphone_protocol`; this trait and its types are
//! intentionally platform-neutral so future backends (e.g. `agent-android` via ADB/UIAutomator)
//! can plug straight into `PhoneClient`, Code Mode (`rquickjs`), and MCP with 1:1 parity.

use std::collections::{BTreeMap, HashMap};
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

use agent_iphone_protocol::{
    AppInfoEntry, AxAction, AxAppInfo, AxElement, AxRect, AxScreen, CdpEvalResult,
    ClipboardContent, ConnectionConfig, CrashFilter, CrashReportContent, CrashReportEntry,
    DEFAULT_CRYPTEX_INSTALL_TIMEOUT, DEFAULT_TAP_HOLD_SECS, DarwinPushEvent, DeviceClass,
    DiscoveredDevice, DiscoveredWifiService, FileDomain, FileTransport, HardwareButton, IconEntry,
    LiveActivityInfo, LiveAudioPacket, LiveHevcFrame, ObjKey, Orientation, PhysicalDeviceInfo,
    PreflightReport, PreflightSnapshot, ProtocolSession, RSD_FEAT_LAUNCH_APP, RSD_FEAT_PASTEBOARD,
    RSD_FEAT_START_MEDIA_STREAM, RSD_FEAT_UNIVERSAL_HID, RSD_SVC_APP_SERVICE, RSD_SVC_DISPLAY,
    RSD_SVC_PASTEBOARD, RSD_SVC_REMOTE_AX, RSD_SVC_UNIVERSAL_HID, RecordingStatus, RsdServiceEntry,
    StreamHealth, SyslogEntry, SyslogFilter, SyslogStatus, TransportKind, WdaClientConfig,
    WdaHttpMethod, WdaHttpRequest, WdaSourceFormat, WebInspectorApp, WebViewTarget,
    WifiServiceKind, build_wda_create_session_request, build_wda_delete_session_request,
    build_wda_screenshot_request, build_wda_source_request, build_wda_status_request,
    build_wda_tap_request, discover_devices, discover_devices_with_options, evaluate_preflight,
    extract_live_activities, fetch_usb_crash_reports_afc, resolve_url_target_app, validate_url,
};
use async_trait::async_trait;
use base64::Engine as _;
use image::{ImageFormat, Rgb, RgbImage};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::Mutex;
use tracing::debug;

use crate::error::{CoreError, CoreResult};

/// Platform-neutral backend contract for controlling a physical or virtual mobile device.
#[async_trait]
pub trait PhoneBackend: Send + Sync {
    /// Platform identifier (`"ios"`, `"android"`, `"mock"`).
    fn platform(&self) -> &'static str;

    /// True if this backend is a synthetic/mock test backend.
    fn is_mock(&self) -> bool {
        false
    }

    /// Synchronously known device UDID / serial (configured or cached), if available.
    fn known_udid(&self) -> Option<String> {
        None
    }

    /// True when `screenshot(true)` produces native/on-device hardware JPEG without host-side
    /// PNG -> RGB -> JPEG transcoding (e.g. physical iOS CoreDevice over Wi-Fi).
    /// Host-PNG drivers (`x86sim`, `ios_simulator`, `android`) return `false` so `observe()`
    /// avoids a pointless synchronous PNG -> JPEG -> RGB round-trip.
    fn prefers_native_jpeg_screenshot(&self) -> bool {
        matches!(self.platform(), "ios" | "mock")
    }

    /// Default bounded timeout for the opportunistic AX probe during `observe()`.
    /// Backends that query out-of-process simulator AX servers (`x86sim`) override this with a
    /// larger budget so multi-device load does not silently drop AX trees to zero elements.
    fn default_ax_probe_timeout(&self) -> Duration {
        Duration::from_millis(2500)
    }

    async fn list_devices(&self) -> CoreResult<Vec<DiscoveredDevice>>;
    async fn list_devices_with_mdns(
        &self,
        _include_mdns: bool,
    ) -> CoreResult<(Vec<DiscoveredDevice>, Vec<DiscoveredWifiService>)> {
        Ok((self.list_devices().await?, Vec::new()))
    }
    async fn status(&self) -> CoreResult<PhysicalDeviceInfo>;
    async fn screenshot(&self, jpeg: bool) -> CoreResult<Vec<u8>>;
    async fn list_apps(
        &self,
        include_hidden: bool,
        include_internal: bool,
        query: Option<&str>,
    ) -> CoreResult<Vec<AppInfoEntry>>;
    async fn resolve_process_bundle_ids(&self, _pids: &[u32]) -> CoreResult<HashMap<u32, String>> {
        Ok(HashMap::new())
    }
    async fn launch_app(
        &self,
        bundle_id: &str,
        arguments: &[String],
        kill_existing: bool,
        environment: Option<&HashMap<String, String>>,
    ) -> CoreResult<u32>;
    async fn terminate_app(&self, bundle_id: &str) -> CoreResult<Vec<u32>>;
    async fn icons(&self) -> CoreResult<Vec<IconEntry>>;
    async fn rotate(&self, direction: &str) -> CoreResult<String>;

    /// Touch & gesture primitives in normalized 16-bit HID coordinates `(0..65535)`.
    async fn tap(&self, hx: u16, hy: u16) -> CoreResult<()>;
    /// Tap with an explicit dwell/hold duration in seconds (default delegates to `tap` or `long_press`).
    async fn tap_with_hold(&self, hx: u16, hy: u16, hold_secs: f64) -> CoreResult<()> {
        if (hold_secs - DEFAULT_TAP_HOLD_SECS).abs() < 1e-6 {
            self.tap(hx, hy).await
        } else {
            self.long_press(hx, hy, hold_secs).await
        }
    }
    async fn double_tap(&self, hx: u16, hy: u16) -> CoreResult<()>;
    async fn long_press(&self, hx: u16, hy: u16, hold_secs: f64) -> CoreResult<()>;
    async fn drag(
        &self,
        x1: u16,
        y1: u16,
        x2: u16,
        y2: u16,
        duration_secs: f64,
        steps: usize,
    ) -> CoreResult<()>;
    /// Trace a continuous multi-point polyline stroke in 16-bit HID coordinates without lifting
    /// contact between waypoints (ideal for PencilKit / Apple Freeform freehand drawing).
    async fn stroke(
        &self,
        points: &[(u16, u16)],
        duration_secs: f64,
        samples: Option<usize>,
    ) -> CoreResult<()> {
        if points.len() < 2 {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                "stroke requires at least 2 waypoints",
            ));
        }
        let segs = points.len() - 1;
        let per_seg_dur = (duration_secs / segs as f64).max(0.05);
        let per_seg_steps = samples.map(|s| (s / segs).max(2)).unwrap_or(6);
        for pair in points.windows(2) {
            self.drag(
                pair[0].0,
                pair[0].1,
                pair[1].0,
                pair[1].1,
                per_seg_dur,
                per_seg_steps,
            )
            .await?;
        }
        Ok(())
    }
    /// Trace a batch of continuous multi-point strokes over a single HID session with `gap_ms`
    /// release separation between strokes.
    async fn strokes(
        &self,
        strokes: &[agent_iphone_protocol::StrokeSegment],
        gap_ms: u64,
    ) -> CoreResult<usize> {
        if strokes.is_empty() {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                "strokes requires at least 1 stroke",
            ));
        }
        let gap = Duration::from_millis(gap_ms.clamp(10, 2000));
        for (idx, seg) in strokes.iter().enumerate() {
            self.stroke(&seg.points, seg.duration_secs, seg.samples)
                .await?;
            if idx + 1 < strokes.len() {
                tokio::time::sleep(gap).await;
            }
        }
        Ok(strokes.len())
    }
    async fn pinch(
        &self,
        cx: u16,
        cy: u16,
        scale: f64,
        rotate_deg: f64,
        duration_secs: f64,
        steps: usize,
    ) -> CoreResult<()>;

    /// Text & hardware input.
    async fn type_text(
        &self,
        text: &str,
        type_method: &str,
        clear: bool,
        submit: bool,
    ) -> CoreResult<String>;
    /// Text input returning `(method_used, optional_clipboard_restore_warning)`.
    /// Defaults to delegating to [`Self::type_text`] with `None` warning.
    async fn type_text_detailed(
        &self,
        text: &str,
        type_method: &str,
        clear: bool,
        submit: bool,
    ) -> CoreResult<(String, Option<String>)> {
        Ok((
            self.type_text(text, type_method, clear, submit).await?,
            None,
        ))
    }
    async fn press_key(&self, key_spec: &str, count: usize) -> CoreResult<()>;
    /// Press a hardware button, holding it for `hold_ms` (the side button needs a long press).
    async fn press_button(&self, button: HardwareButton, hold_ms: u64) -> CoreResult<()>;

    /// Power / virtual HID lifecycle.
    async fn keep_awake_pulse(&self) -> CoreResult<()>;
    async fn sleep_hid_and_display(&self) -> CoreResult<()>;
    /// Force-connect (if no session is currently open) and stop any active or orphaned on-device
    /// `DisplayService` media stream and virtual HID surface so iOS Camera, Face ID, and software
    /// keyboard recover immediately.
    async fn reset_display_stream(&self) -> CoreResult<()> {
        self.sleep_hid_and_display().await
    }
    async fn display_status(&self) -> CoreResult<Value>;

    /// Accessibility tree.
    async fn read_ax(
        &self,
        max_age: Option<Duration>,
        full: bool,
        include_offscreen: bool,
        raw: bool,
    ) -> CoreResult<(u64, AxScreen)>;

    /// Bounded, non-evicting accessibility probe for hot-path guards (`resolve_foreground_context`,
    /// `ensure_input_unlocked`). Implementations that hold a persistent session should enforce
    /// `timeout` inside the session so a slow/unresponsive AX server never tears down the tunnel.
    async fn probe_ax_fast(
        &self,
        max_age: Option<Duration>,
        timeout: Duration,
    ) -> CoreResult<(u64, AxScreen)> {
        match tokio::time::timeout(timeout, self.read_ax(max_age, false, false, false)).await {
            Ok(res) => res,
            Err(_) => Err(CoreError::Protocol(
                agent_iphone_protocol::ProtocolError::AxTimeout(format!(
                    "probe_ax_fast timed out after {:.1}s",
                    timeout.as_secs_f64()
                )),
            )),
        }
    }

    /// File transfer.
    async fn push_file(
        &self,
        local_path: &Path,
        remote_path: &str,
        domain: FileDomain,
        identifier: Option<&str>,
        transport: FileTransport,
    ) -> CoreResult<u64>;
    async fn pull_file(
        &self,
        remote_path: &str,
        local_path: &Path,
        overwrite: bool,
        domain: FileDomain,
        identifier: Option<&str>,
        transport: FileTransport,
    ) -> CoreResult<u64>;

    /// System log streaming.
    async fn syslog_start(&self, pid: Option<u32>) -> CoreResult<SyslogStatus>;
    async fn syslog_read(&self, filter: &SyslogFilter) -> CoreResult<Vec<SyslogEntry>>;
    async fn syslog_stop(&self) -> CoreResult<SyslogStatus>;
    async fn syslog_status(&self) -> CoreResult<SyslogStatus>;

    /// Native screen recording (HEVC MP4 without ffmpeg).
    async fn record_start(
        &self,
        output_path: std::path::PathBuf,
        display_id: i64,
        rotation: u16,
        max_seconds: Option<f64>,
    ) -> CoreResult<RecordingStatus>;
    async fn record_stop(&self) -> CoreResult<RecordingStatus>;
    async fn record_status(&self) -> CoreResult<RecordingStatus>;

    /// Optional 4-stage DDI / Developer Mode preflight diagnostics & live RSD capabilities.
    async fn preflight(&self) -> CoreResult<Option<PreflightReport>> {
        Ok(None)
    }

    /// Retrieve device crash reports via AFC (`CrashReports`).
    ///
    /// Implementations MUST return a structured error when crash report retrieval is
    /// unavailable rather than silently returning an empty list.
    async fn crashes(&self, _udid: Option<&str>, _limit: usize) -> CoreResult<Value> {
        Err(CoreError::with_details(
            "CRASH_REPORTS_UNAVAILABLE",
            format!(
                "Crash report retrieval is not implemented for platform {:?}.",
                self.platform()
            ),
            Some("Connect a physical iOS device over USB with AFC enabled.".into()),
            serde_json::json!({ "platform": self.platform() }),
        ))
    }

    /// Retrieve device crash reports with optional process/retired filtering pushed down to the
    /// transport layer so backends do not over-fetch hundreds of files just to filter post-hoc.
    async fn crashes_filtered(
        &self,
        udid: Option<&str>,
        limit: usize,
        process: Option<&str>,
        include_retired: bool,
    ) -> CoreResult<Value> {
        let proc_filter = process.map(str::trim).filter(|s| !s.is_empty());
        let fetch_limit = if proc_filter.is_some() || !include_retired {
            limit.saturating_mul(10).clamp(200, 2000)
        } else {
            limit
        };
        self.crashes(udid, fetch_limit).await
    }

    /// Monotonic tunnel generation counter (bumped whenever a fresh session is established).
    fn tunnel_generation(&self) -> u64 {
        0
    }

    /// Inspect live HEVC [`StreamHealth`] (including zero-decode [`MotionMeter`]) if a
    /// CoreDevice `DisplayService` stream is currently active.
    async fn live_stream_health(&self) -> CoreResult<Option<StreamHealth>> {
        Ok(None)
    }

    /// Subscribe to live depacketized HEVC frames (`(cached_latest_keyframe, receiver)`) when
    /// supported by the transport. Returns `Ok(None)` when live HEVC UDP streaming is unsupported.
    async fn subscribe_hevc_stream(
        &self,
    ) -> CoreResult<
        Option<(
            Option<LiveHevcFrame>,
            tokio::sync::broadcast::Receiver<LiveHevcFrame>,
        )>,
    > {
        Ok(None)
    }

    /// Subscribe to live CoreDevice system audio RTP packets (`audio_udp`) when supported.
    async fn subscribe_audio_stream(
        &self,
    ) -> CoreResult<Option<tokio::sync::broadcast::Receiver<LiveAudioPacket>>> {
        Ok(None)
    }

    /// Enumerate inspectable Safari / `WKWebView` applications and page targets via
    /// `com.apple.webinspector`.
    async fn webview_list(&self) -> CoreResult<(Vec<WebInspectorApp>, Vec<WebViewTarget>)> {
        Err(CoreError::coded(
            "WEBVIEW_UNSUPPORTED",
            format!(
                "WebInspector / WebView inspection is not supported on backend {:?}.",
                self.platform()
            ),
        ))
    }

    /// Evaluate JavaScript inside an inspectable Safari / `WKWebView` page target via CDP
    /// `Runtime.evaluate`.
    async fn webview_eval(
        &self,
        _app_id: Option<&str>,
        _page_id: Option<u64>,
        _expression: &str,
        _await_promise: bool,
    ) -> CoreResult<CdpEvalResult> {
        Err(CoreError::coded(
            "WEBVIEW_UNSUPPORTED",
            format!(
                "WebInspector / WebView evaluation is not supported on backend {:?}.",
                self.platform()
            ),
        ))
    }

    /// Deep WebView inspection supporting `"dom"`, `"console"`, and `"network"`.
    async fn webview_inspect_rich(
        &self,
        _mode: &str,
        _bundle_id: Option<&str>,
        _arg: Option<&str>,
        _collect_ms: u64,
    ) -> CoreResult<Value> {
        Err(CoreError::coded(
            "WEBVIEW_UNSUPPORTED",
            format!(
                "Rich WebInspector inspection is not supported on backend {:?}.",
                self.platform()
            ),
        ))
    }

    /// Resolve the target application bundle ID for `url` without launching the app,
    /// allowing pre-launch `ControlPolicy` enforcement on custom third-party URL schemes.
    async fn resolve_url_bundle(
        &self,
        url: &str,
        explicit_bundle_id: Option<&str>,
    ) -> CoreResult<Option<String>> {
        Ok(resolve_url_target_app(url, explicit_bundle_id, None)
            .ok()
            .map(|t| t.bundle_id))
    }

    /// Open a web or custom-scheme URL / deep link. Returns `(resolved_bundle_id, pid)`.
    async fn open_url(&self, _url: &str, _bundle_id: Option<&str>) -> CoreResult<(String, u32)> {
        Err(CoreError::coded(
            "UNSUPPORTED",
            format!(
                "open_url is not supported on backend {:?}.",
                self.platform()
            ),
        ))
    }

    /// Install or upgrade an app package (`.ipa`/`.app`/`.apk`).
    async fn install_app(&self, _local_path: &Path, _upgrade: bool) -> CoreResult<Value> {
        Err(CoreError::coded(
            "UNSUPPORTED",
            format!(
                "install_app is not supported on backend {:?}.",
                self.platform()
            ),
        ))
    }

    /// Uninstall an installed application by bundle/package identifier.
    async fn uninstall_app(&self, _bundle_id: &str) -> CoreResult<()> {
        Err(CoreError::coded(
            "UNSUPPORTED",
            format!(
                "uninstall_app is not supported on backend {:?}.",
                self.platform()
            ),
        ))
    }

    /// Read active UI appearance (`"light"` or `"dark"`).
    async fn get_appearance(&self) -> CoreResult<String> {
        Err(CoreError::coded(
            "UNSUPPORTED",
            format!(
                "get_appearance is not supported on backend {:?}.",
                self.platform()
            ),
        ))
    }

    /// Switch UI appearance (`"light"` or `"dark"`).
    async fn set_appearance(&self, _style: &str) -> CoreResult<String> {
        Err(CoreError::coded(
            "UNSUPPORTED",
            format!(
                "set_appearance is not supported on backend {:?}.",
                self.platform()
            ),
        ))
    }

    /// Toggle Reduce Motion accessibility setting.
    async fn set_reduce_motion(&self, _enabled: bool) -> CoreResult<()> {
        Err(CoreError::coded(
            "UNSUPPORTED",
            format!(
                "set_reduce_motion is not supported on backend {:?}.",
                self.platform()
            ),
        ))
    }

    /// Configure Dynamic Type text size.
    async fn set_text_size(&self, _size: &str) -> CoreResult<()> {
        Err(CoreError::coded(
            "UNSUPPORTED",
            format!(
                "set_text_size is not supported on backend {:?}.",
                self.platform()
            ),
        ))
    }

    /// Pin simulated GPS coordinates `(latitude, longitude)`.
    async fn set_location(&self, _latitude: f64, _longitude: f64) -> CoreResult<()> {
        Err(CoreError::coded(
            "UNSUPPORTED",
            format!(
                "set_location is not supported on backend {:?}.",
                self.platform()
            ),
        ))
    }

    /// Clear active simulated GPS location.
    async fn clear_location(&self) -> CoreResult<()> {
        Err(CoreError::coded(
            "UNSUPPORTED",
            format!(
                "clear_location is not supported on backend {:?}.",
                self.platform()
            ),
        ))
    }

    /// List built-in simulated location scenarios.
    async fn list_location_scenarios(&self) -> CoreResult<Vec<String>> {
        Err(CoreError::coded(
            "UNSUPPORTED",
            format!(
                "list_location_scenarios is not supported on backend {:?}.",
                self.platform()
            ),
        ))
    }

    /// List files in a remote device directory.
    async fn list_files(
        &self,
        _domain: FileDomain,
        _identifier: Option<&str>,
        _remote_path: &str,
    ) -> CoreResult<Vec<String>> {
        Err(CoreError::coded(
            "UNSUPPORTED",
            format!(
                "list_files is not supported on backend {:?}.",
                self.platform()
            ),
        ))
    }

    /// Capture live network packets via `pcapd` (optionally writing a `0600` `.pcap`).
    async fn capture_traffic(
        &self,
        _duration: Duration,
        _max_packets: usize,
        _pcap_path: Option<&Path>,
        _process_filter: Option<&str>,
    ) -> CoreResult<Value> {
        Err(CoreError::coded(
            "UNSUPPORTED",
            format!(
                "capture_traffic is not supported on backend {:?}.",
                self.platform()
            ),
        ))
    }

    /// Query mounted Cryptexes (including DeveloperDiskImage).
    async fn mounted_cryptexes(&self) -> CoreResult<Vec<(String, String)>> {
        Err(CoreError::coded(
            "UNSUPPORTED",
            format!(
                "mounted_cryptexes is not supported on backend {:?}.",
                self.platform()
            ),
        ))
    }

    /// Personalize and mount a Cryptex1 DeveloperDiskImage bundle from `restore_dir`.
    async fn install_cryptex_ddi_dir(&self, _restore_dir: &Path) -> CoreResult<(String, String)> {
        Err(CoreError::coded(
            "UNSUPPORTED",
            format!(
                "install_cryptex_ddi_dir is not supported on backend {:?}.",
                self.platform()
            ),
        ))
    }

    /// Personalize and mount a Personalized DeveloperDiskImage bundle (`iOS 17..=25`) over USB.
    async fn install_personalized_ddi_dir(&self, _restore_dir: &Path) -> CoreResult<()> {
        Err(CoreError::coded(
            "UNSUPPORTED",
            format!(
                "install_personalized_ddi_dir is not supported on backend {:?}.",
                self.platform()
            ),
        ))
    }

    /// Read structured Dynamic Island and Lock Screen Live Activity cards.
    async fn live_activities(&self) -> CoreResult<Vec<LiveActivityInfo>> {
        Err(CoreError::coded(
            "UNSUPPORTED",
            format!(
                "live_activities is not supported on backend {:?}.",
                self.platform()
            ),
        ))
    }

    /// Subscribe to live Darwin notification push events when available (enables zero-poll `<5ms`
    /// wait wakeups and MCP `resources/subscribe` updates).
    async fn subscribe_push_events(
        &self,
    ) -> Option<tokio::sync::broadcast::Receiver<DarwinPushEvent>> {
        None
    }

    /// Read the device's general clipboard (text + UTI metadata + image presence).
    async fn get_clipboard(&self) -> CoreResult<ClipboardContent> {
        Err(CoreError::coded(
            "UNSUPPORTED",
            format!(
                "get_clipboard is not supported on backend {:?}.",
                self.platform()
            ),
        ))
    }

    /// Write plain UTF-8 text to the device's general clipboard (`localOnly: true` on CoreDevice).
    async fn set_clipboard_text(&self, _text: &str) -> CoreResult<Value> {
        Err(CoreError::coded(
            "UNSUPPORTED",
            format!(
                "set_clipboard_text is not supported on backend {:?}.",
                self.platform()
            ),
        ))
    }

    /// Write an encoded image (`public.png` or `public.jpeg`) to the device's general clipboard.
    async fn set_clipboard_image(&self, _bytes: &[u8], _uti: &str) -> CoreResult<Value> {
        Err(CoreError::coded(
            "UNSUPPORTED",
            format!(
                "set_clipboard_image is not supported on backend {:?}.",
                self.platform()
            ),
        ))
    }

    /// Perform a native accessibility action directly on a resolved AX element (`activate`,
    /// `increment`, `decrement`, `scroll_to_visible`, `show_menu`, `magic_tap`).
    async fn ax_perform_action(
        &self,
        _key: Option<ObjKey>,
        _element_id: Option<&str>,
        _label: Option<&str>,
        _action: AxAction,
    ) -> CoreResult<Value> {
        Err(CoreError::coded(
            "UNSUPPORTED",
            format!(
                "ax_perform_action is not supported on backend {:?}.",
                self.platform()
            ),
        ))
    }
}

pub(crate) fn validate_coordinates(latitude: f64, longitude: f64) -> CoreResult<()> {
    if !latitude.is_finite() || !(-90.0..=90.0).contains(&latitude) {
        return Err(CoreError::coded(
            "INVALID_PARAMS",
            format!("latitude must be a finite number in -90.0..=90.0, got {latitude}"),
        ));
    }
    if !longitude.is_finite() || !(-180.0..=180.0).contains(&longitude) {
        return Err(CoreError::coded(
            "INVALID_PARAMS",
            format!("longitude must be a finite number in -180.0..=180.0, got {longitude}"),
        ));
    }
    Ok(())
}

fn crash_content_to_json(content: &CrashReportContent) -> Value {
    let mut obj = serde_json::to_value(&content.entry)
        .ok()
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default();
    obj.insert(
        "summary".into(),
        serde_json::json!({
            "app_name": content.summary.app_name,
            "bundle_id": content.summary.bundle_id,
            "os_version": content.summary.os_version,
            "bug_type": content.summary.bug_type,
            "exception_type": content.summary.exception_type,
            "termination_reason": content.summary.termination_reason,
            "termination_indicator": content.summary.termination_reason,
            "timestamp": content.summary.timestamp,
        }),
    );
    Value::Object(obj)
}

/// Drop guard around an active session mutex slot.
///
/// While `armed == true`, dropping the guard (for example when an in-flight RPC future is
/// cancelled by client disconnect, MCP `notifications/cancelled`, or a timeout) immediately
/// evicts the potentially half-framed/wedged session (`*guard = None`) before unlocking the
/// mutex so the next caller always reconnects cleanly instead of inheriting a dead stream.
struct SessionSlotGuard<'a, S> {
    guard: tokio::sync::MutexGuard<'a, Option<S>>,
    armed: bool,
}

impl<'a, S> SessionSlotGuard<'a, S> {
    fn new(guard: tokio::sync::MutexGuard<'a, Option<S>>) -> Self {
        Self { guard, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl<S> Drop for SessionSlotGuard<'_, S> {
    fn drop(&mut self) {
        if self.armed {
            *self.guard = None;
        }
    }
}

fn should_reset_session_on_protocol_error(err: &agent_iphone_protocol::ProtocolError) -> bool {
    matches!(
        err,
        agent_iphone_protocol::ProtocolError::Connection(_)
            | agent_iphone_protocol::ProtocolError::Timeout(_)
            | agent_iphone_protocol::ProtocolError::Idevice(_)
            | agent_iphone_protocol::ProtocolError::Io(_)
    )
}

/// Execute an async operation against any mutex-protected session slot with:
/// - bounded connect timeout,
/// - bounded per-operation safety-net timeout,
/// - automatic session eviction on timeout, transport error, or future cancellation.
macro_rules! guarded_session_call {
    (
        $session:expr,
        $generation:expr,
        $op:expr,
        $connect_timeout:expr,
        $call_timeout:expr,
        $connect:expr,
        |$s:ident| $body:expr
    ) => {{
        async {
            let connect_timeout: Duration = $connect_timeout;
            let call_timeout: Duration = $call_timeout;
            let guard = $session.lock().await;
            let mut slot = SessionSlotGuard::new(guard);
            if slot.guard.is_none() {
                let sess = tokio::time::timeout(connect_timeout, Box::pin($connect))
                    .await
                    .map_err(|_| {
                        CoreError::Protocol(agent_iphone_protocol::ProtocolError::Timeout(format!(
                            "connect before {} timed out after {:.1}s",
                            $op,
                            connect_timeout.as_secs_f64()
                        )))
                    })??;
                $generation.fetch_add(1, Ordering::SeqCst);
                *slot.guard = Some(sess);
            }
            let res = {
                let $s = slot.guard.as_mut().unwrap();
                tokio::time::timeout(call_timeout, Box::pin($body)).await
            };
            match res {
                Ok(Ok(val)) => {
                    slot.disarm();
                    Ok(val)
                }
                Ok(Err(err)) => {
                    if !should_reset_session_on_protocol_error(&err) {
                        slot.disarm();
                    }
                    Err(err.into())
                }
                Err(_) => {
                    // Keep `slot` armed so Drop evicts the stalled session before releasing the mutex.
                    Err(CoreError::Protocol(
                        agent_iphone_protocol::ProtocolError::Timeout(format!(
                            "{} timed out after {:.1}s (session reset)",
                            $op,
                            call_timeout.as_secs_f64()
                        )),
                    ))
                }
            }
        }
        .await
    }};
}

/// Real iOS 27+ physical device backend powered by `agent-iphone-protocol` (`idevice`).
pub struct IosCoreDeviceBackend {
    config: ConnectionConfig,
    session: Mutex<Option<ProtocolSession>>,
    tunnel_generation: AtomicU64,
    last_device_info: std::sync::RwLock<Option<PhysicalDeviceInfo>>,
}

impl IosCoreDeviceBackend {
    pub fn new(config: ConnectionConfig) -> Self {
        Self {
            config,
            session: Mutex::new(None),
            tunnel_generation: AtomicU64::new(0),
            last_device_info: std::sync::RwLock::new(None),
        }
    }

    fn append_configured_wifi_device(&self, devices: &mut Vec<DiscoveredDevice>) {
        let cached_info = self
            .last_device_info
            .read()
            .ok()
            .and_then(|slot| slot.clone());

        // Resolve configured Tailscale or Wi-Fi target (explicit config or env).
        let (addr_opt, port_opt, mut conn_type, configured_udid) =
            if let Ok(Some(target)) = self.config.resolved_tailnet_target() {
                (
                    Some(target.ip.to_string()),
                    Some(target.remote_pairing_port),
                    "Tailscale".to_string(),
                    target.udid.or_else(|| self.known_udid()),
                )
            } else if let Some(raw_host) = self
                .config
                .wifi_host
                .clone()
                .or_else(|| std::env::var("AGENT_IPHONE_WIFI_HOST").ok())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
            {
                let (host, inline_port) = split_host_and_optional_port(&raw_host);
                let env_port = std::env::var("AGENT_IPHONE_WIFI_PORT")
                    .ok()
                    .and_then(|s| s.trim().parse::<u16>().ok());
                let port = inline_port.or(self.config.wifi_port).or(env_port);
                let ct = if is_tailscale_cgnat_ip(&host) {
                    "Tailscale"
                } else {
                    "Wi-Fi"
                };
                (Some(host), port, ct.to_string(), self.known_udid())
            } else if let Some(ref info) = cached_info
                && info.transport == TransportKind::Wifi
            {
                (None, None, "Wi-Fi".to_string(), Some(info.udid.clone()))
            } else {
                return;
            };

        // Enrich with saved Wi-Fi endpoint metadata (UDID/port/name) if available.
        let saved_match = addr_opt.as_deref().and_then(|addr| {
            agent_iphone_protocol::list_saved_wifi_endpoints()
                .into_iter()
                .find(|ep| ep.ip == addr)
        });
        let cached_matches = cached_info.as_ref().filter(|info| {
            info.transport == TransportKind::Wifi
                || configured_udid
                    .as_deref()
                    .is_some_and(|u| u.eq_ignore_ascii_case(&info.udid))
                || saved_match
                    .as_ref()
                    .is_some_and(|ep| ep.udid.eq_ignore_ascii_case(&info.udid))
        });

        let udid = cached_matches
            .map(|i| i.udid.clone())
            .or_else(|| saved_match.as_ref().map(|ep| ep.udid.clone()))
            .or(configured_udid)
            .or_else(|| addr_opt.as_ref().map(|a| format!("wifi:{a}")))
            .unwrap_or_else(|| "wifi:configured".to_string());
        let port = port_opt.or_else(|| saved_match.as_ref().map(|ep| ep.port));
        let name = cached_matches
            .and_then(|i| i.device_name.clone())
            .or_else(|| saved_match.as_ref().and_then(|ep| ep.name.clone()));
        let product_type = cached_matches.and_then(|i| i.product_type.clone());
        let ios_version = cached_matches.and_then(|i| i.ios_version.clone());
        if let Some(ref addr) = addr_opt
            && is_tailscale_cgnat_ip(addr)
        {
            conn_type = "Tailscale".to_string();
        }

        // Deduplicate against already-discovered Wi-Fi/tunneld entries, enriching missing metadata.
        if let Some(existing) = devices.iter_mut().find(|d| {
            (addr_opt.is_some() && d.address == addr_opt)
                || (d.transport == TransportKind::Wifi
                    && !udid.starts_with("wifi:")
                    && d.udid.eq_ignore_ascii_case(&udid))
        }) {
            if existing.name.is_none() {
                existing.name = name;
            }
            if existing.product_type.is_none() {
                existing.product_type = product_type;
            }
            if existing.ios_version.is_none() {
                existing.ios_version = ios_version;
            }
            if existing.port.is_none() {
                existing.port = port;
            }
            return;
        }

        devices.push(DiscoveredDevice {
            udid,
            connection_type: conn_type,
            transport: TransportKind::Wifi,
            name,
            product_type,
            ios_version,
            address: addr_opt,
            port,
            paired: true,
        });
    }

    /// Safety-net connect timeout (slightly above `ConnectionConfig::effective_timeout()`).
    fn connect_timeout(&self) -> Duration {
        self.config.effective_timeout() + Duration::from_secs(5)
    }

    /// Safety-net per-RPC timeout at the backend mutex boundary.
    fn call_timeout(&self) -> Duration {
        self.config.effective_timeout() + Duration::from_secs(10)
    }

    fn handle_session_result<T>(
        guard: &mut Option<ProtocolSession>,
        res: agent_iphone_protocol::ProtocolResult<T>,
    ) -> CoreResult<T> {
        match res {
            Ok(val) => Ok(val),
            Err(err) => {
                if should_reset_session_on_protocol_error(&err) {
                    *guard = None;
                }
                Err(err.into())
            }
        }
    }
}

fn split_host_and_optional_port(raw: &str) -> (String, Option<u16>) {
    let trimmed = raw.trim();
    if let Ok(sock) = trimmed.parse::<std::net::SocketAddr>() {
        return (sock.ip().to_string(), Some(sock.port()));
    }
    if let Some(rest) = trimmed.strip_prefix('[')
        && let Some((host, tail)) = rest.split_once(']')
    {
        let port = tail.strip_prefix(':').and_then(|p| p.parse::<u16>().ok());
        return (host.to_string(), port);
    }
    if trimmed.matches(':').count() == 1
        && let Some((host, port_str)) = trimmed.rsplit_once(':')
        && let Ok(port) = port_str.parse::<u16>()
    {
        return (host.to_string(), Some(port));
    }
    (trimmed.to_string(), None)
}

fn is_tailscale_cgnat_ip(host: &str) -> bool {
    host.parse::<std::net::Ipv4Addr>()
        .is_ok_and(|ip| ip.octets()[0] == 100 && (64..=127).contains(&ip.octets()[1]))
}

macro_rules! ios_call_timeout {
    ($self:expr, $op:expr, $timeout:expr, |$s:ident| $body:expr) => {{
        guarded_session_call!(
            &$self.session,
            &$self.tunnel_generation,
            $op,
            $self.connect_timeout(),
            $timeout,
            ProtocolSession::connect(&$self.config),
            |$s| $body
        )
    }};
}

macro_rules! ios_call {
    ($self:expr, $op:expr, |$s:ident| $body:expr) => {{
        let timeout = $self.call_timeout();
        ios_call_timeout!($self, $op, timeout, |$s| $body)
    }};
}

impl IosCoreDeviceBackend {
    /// Upgrade a bare timeout into `DEVICE_LOCKED` when the screen proves it.
    ///
    /// App services do not answer while the iPhone is on its lock screen, but no
    /// machine-readable channel says so on every build (see
    /// [`crate::lockscreen`]). Only a timeout is ever rewritten, and only when a
    /// fresh frame shows lock-screen text, so this can improve an explanation
    /// but never invent one.
    async fn explain_timeout(&self, err: CoreError, operation: &str) -> CoreError {
        if !matches!(
            &err,
            CoreError::Protocol(agent_iphone_protocol::ProtocolError::Timeout(_))
        ) {
            return err;
        }
        let screen = crate::lockscreen::probe_lock_screen(
            || async { ios_call!(self, "screenshot", |s| s.screenshot(true)) },
            Duration::from_secs(8),
        )
        .await;

        match screen {
            Some(true) => {
                tracing::info!("{operation} timed out and the screen shows a lock screen");
                CoreError::Protocol(agent_iphone_protocol::ProtocolError::DeviceLocked {
                    operation: operation.to_string(),
                })
            }
            // A frame arrived and it is not a lock screen, yet the app services
            // are silent: the tunnel is healthy and something else on the device
            // is holding them. iOS serialises app-service traffic per developer
            // session, so a second host -- Xcode, another agent-iphone, a daemon
            // left running over Wi-Fi -- looks exactly like a dead device.
            Some(false) => {
                tracing::info!("{operation} timed out while display and HID still answer");
                CoreError::with_hint(
                    "APPSERVICE_UNAVAILABLE",
                    format!(
                        "operation timed out: {operation} did not answer, but the display and HID \
                         services did, so the tunnel is up and the app services are being held"
                    ),
                    "Either another host or process holds this iPhone's developer session \
                     (iOS serialises app services per session) or the device's app service is \
                     stuck. Check other machines for Xcode, `devicectl`, the MCP server or \
                     `agent-iphone daemon start` -- especially over Wi-Fi, which \
                     `agent-iphone devices` reports as transport `wifi`. If nothing else is \
                     connected, restart the iPhone: that clears a stuck app service, and no \
                     other service can clear it.",
                )
            }
            None => err,
        }
    }

    /// Pre-flight HID gate check run strictly BEFORE any touch frame is sent (`NoEffect`).
    /// If the idle Wi-Fi tunnel dropped while asleep (`device socket io failed`), evicts the dead
    /// session and performs one clean reconnect + gate warmup so the gesture succeeds immediately.
    async fn ensure_hid_gate_ready(&self) -> CoreResult<()> {
        match ios_call!(self, "warm_hid_gate", |s| s.warm_hid_gate()) {
            Ok(()) => Ok(()),
            Err(CoreError::Protocol(ref e)) if should_reset_session_on_protocol_error(e) => {
                ios_call!(self, "warm_hid_gate_retry", |s| s.warm_hid_gate())
            }
            Err(err) => Err(err),
        }
    }

    async fn mounted_cryptexes_impl(&self) -> CoreResult<Vec<(String, String)>> {
        let connect_timeout = self.connect_timeout();
        let call_timeout = self.call_timeout();
        let guard = self.session.lock().await;
        let mut slot = SessionSlotGuard::new(guard);
        if slot.guard.is_none() {
            let sess =
                tokio::time::timeout(connect_timeout, ProtocolSession::connect(&self.config))
                    .await
                    .map_err(|_| {
                        CoreError::Protocol(agent_iphone_protocol::ProtocolError::Timeout(format!(
                            "connect before mounted_cryptexes timed out after {:.1}s",
                            connect_timeout.as_secs_f64()
                        )))
                    })??;
            self.tunnel_generation.fetch_add(1, Ordering::SeqCst);
            *slot.guard = Some(sess);
        }
        let mut sess = slot.guard.take().unwrap();
        let handle = tokio::runtime::Handle::current();
        let join_res = tokio::time::timeout(
            call_timeout,
            tokio::task::spawn_blocking(move || {
                handle.block_on(async move {
                    let res = sess.mounted_cryptexes().await;
                    (sess, res)
                })
            }),
        )
        .await;
        match join_res {
            Ok(Ok((sess, Ok(val)))) => {
                *slot.guard = Some(sess);
                slot.disarm();
                Ok(val)
            }
            Ok(Ok((sess, Err(err)))) => {
                if !should_reset_session_on_protocol_error(&err) {
                    *slot.guard = Some(sess);
                    slot.disarm();
                }
                Err(err.into())
            }
            Ok(Err(join_err)) => Err(CoreError::coded(
                "INTERNAL",
                format!("mounted_cryptexes task failed: {join_err}"),
            )),
            Err(_) => Err(CoreError::Protocol(
                agent_iphone_protocol::ProtocolError::Timeout(format!(
                    "mounted_cryptexes timed out after {:.1}s (session reset)",
                    call_timeout.as_secs_f64()
                )),
            )),
        }
    }

    async fn install_cryptex_ddi_dir_impl(
        &self,
        restore_dir: std::path::PathBuf,
    ) -> CoreResult<(String, String)> {
        let connect_timeout = self.connect_timeout();
        let call_timeout = self
            .call_timeout()
            .max(DEFAULT_CRYPTEX_INSTALL_TIMEOUT + Duration::from_secs(15));
        let guard = self.session.lock().await;
        let mut slot = SessionSlotGuard::new(guard);
        if slot.guard.is_none() {
            let sess =
                tokio::time::timeout(connect_timeout, ProtocolSession::connect(&self.config))
                    .await
                    .map_err(|_| {
                        CoreError::Protocol(agent_iphone_protocol::ProtocolError::Timeout(format!(
                            "connect before install_cryptex_ddi_dir timed out after {:.1}s",
                            connect_timeout.as_secs_f64()
                        )))
                    })??;
            self.tunnel_generation.fetch_add(1, Ordering::SeqCst);
            *slot.guard = Some(sess);
        }
        let mut sess = slot.guard.take().unwrap();
        let handle = tokio::runtime::Handle::current();
        let join_res = tokio::time::timeout(
            call_timeout,
            tokio::task::spawn_blocking(move || {
                handle.block_on(async move {
                    let res = sess.install_cryptex_ddi_dir(&restore_dir).await;
                    (sess, res)
                })
            }),
        )
        .await;
        match join_res {
            Ok(Ok((sess, Ok(val)))) => {
                *slot.guard = Some(sess);
                slot.disarm();
                Ok(val)
            }
            Ok(Ok((sess, Err(err)))) => {
                if !should_reset_session_on_protocol_error(&err) {
                    *slot.guard = Some(sess);
                    slot.disarm();
                }
                Err(err.into())
            }
            Ok(Err(join_err)) => Err(CoreError::coded(
                "INTERNAL",
                format!("install_cryptex_ddi_dir task failed: {join_err}"),
            )),
            Err(_) => Err(CoreError::Protocol(
                agent_iphone_protocol::ProtocolError::Timeout(format!(
                    "install_cryptex_ddi_dir timed out after {:.1}s (session reset)",
                    call_timeout.as_secs_f64()
                )),
            )),
        }
    }
}

#[async_trait]
impl PhoneBackend for IosCoreDeviceBackend {
    fn platform(&self) -> &'static str {
        "ios"
    }

    fn known_udid(&self) -> Option<String> {
        self.config
            .udid
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
    }

    async fn list_devices(&self) -> CoreResult<Vec<DiscoveredDevice>> {
        let mut devices = discover_devices(self.config.tunneld_addr.as_deref()).await;
        self.append_configured_wifi_device(&mut devices);
        Ok(devices)
    }

    async fn list_devices_with_mdns(
        &self,
        include_mdns: bool,
    ) -> CoreResult<(Vec<DiscoveredDevice>, Vec<DiscoveredWifiService>)> {
        let (mut devices, mdns) =
            discover_devices_with_options(self.config.tunneld_addr.as_deref(), include_mdns).await;
        self.append_configured_wifi_device(&mut devices);
        Ok((devices, mdns))
    }

    async fn status(&self) -> CoreResult<PhysicalDeviceInfo> {
        let info = ios_call!(self, "status", |s| s.device_info())?;
        if let Ok(mut slot) = self.last_device_info.write() {
            *slot = Some(info.clone());
        }
        Ok(info)
    }

    async fn screenshot(&self, jpeg: bool) -> CoreResult<Vec<u8>> {
        // Large 16-bit Display-P3 PNG frames from active camera/Metal viewfinders (~16 MB)
        // over Wi-Fi/Tailscale can exceed the default 30s call timeout; keep at least 55s headroom.
        let timeout = self.call_timeout().max(Duration::from_secs(55));
        let first = ios_call_timeout!(self, "screenshot", timeout, |s| s.screenshot(jpeg));
        match first {
            Ok(bytes) => Ok(bytes),
            Err(CoreError::Protocol(ref proto_err))
                if agent_iphone_protocol::is_transient_screenshot_error(proto_err) =>
            {
                // Screenshot is purely read-only: if a Metal/AVCapture transition wedged the
                // tunnel or capture socket mid-frame, evict the session and perform one clean
                // reconnect + retry after a short settle delay.
                {
                    let mut guard = self.session.lock().await;
                    *guard = None;
                }
                tokio::time::sleep(Duration::from_millis(400)).await;
                ios_call_timeout!(self, "screenshot_retry", timeout, |s| s.screenshot(jpeg))
            }
            Err(err) => Err(err),
        }
    }

    async fn list_apps(
        &self,
        include_hidden: bool,
        include_internal: bool,
        query: Option<&str>,
    ) -> CoreResult<Vec<AppInfoEntry>> {
        let called = ios_call!(self, "list_apps", |s| s.list_apps(
            include_hidden,
            include_internal,
            query
        ));
        match called {
            Ok(apps) => Ok(apps),
            Err(err) => Err(self.explain_timeout(err, "list_apps").await),
        }
    }

    async fn resolve_process_bundle_ids(&self, pids: &[u32]) -> CoreResult<HashMap<u32, String>> {
        ios_call!(self, "resolve_process_bundle_ids", |s| s
            .resolve_process_bundle_ids(pids))
    }

    async fn launch_app(
        &self,
        bundle_id: &str,
        arguments: &[String],
        kill_existing: bool,
        environment: Option<&HashMap<String, String>>,
    ) -> CoreResult<u32> {
        let called = ios_call!(self, "launch_app", |s| s.launch_app(
            bundle_id,
            arguments,
            kill_existing,
            environment
        ));
        match called {
            Ok(pid) => Ok(pid),
            Err(err) => Err(self.explain_timeout(err, "launch_app").await),
        }
    }

    async fn terminate_app(&self, bundle_id: &str) -> CoreResult<Vec<u32>> {
        let called = ios_call!(self, "terminate_app", |s| s.terminate_app(bundle_id));
        match called {
            Ok(pids) => Ok(pids),
            Err(err) => Err(self.explain_timeout(err, "terminate_app").await),
        }
    }

    async fn icons(&self) -> CoreResult<Vec<IconEntry>> {
        ios_call!(self, "icons", |s| s.icons())
    }

    async fn rotate(&self, direction: &str) -> CoreResult<String> {
        ios_call!(self, "rotate", |s| s.rotate(direction))
    }

    async fn tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
        self.ensure_hid_gate_ready().await?;
        ios_call!(self, "tap", |s| s.hid_tap(hx, hy))
    }

    async fn tap_with_hold(&self, hx: u16, hy: u16, hold_secs: f64) -> CoreResult<()> {
        self.ensure_hid_gate_ready().await?;
        let extra = safe_extra_duration(hold_secs, 20.0);
        ios_call_timeout!(self, "tap_with_hold", self.call_timeout() + extra, |s| s
            .hid_tap_with_hold(hx, hy, hold_secs))
    }

    async fn double_tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
        self.ensure_hid_gate_ready().await?;
        ios_call!(self, "double_tap", |s| s.hid_double_tap(hx, hy))
    }

    async fn long_press(&self, hx: u16, hy: u16, hold_secs: f64) -> CoreResult<()> {
        self.ensure_hid_gate_ready().await?;
        let extra = safe_extra_duration(hold_secs, 20.0);
        ios_call_timeout!(self, "long_press", self.call_timeout() + extra, |s| s
            .hid_long_press(hx, hy, hold_secs))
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
        self.ensure_hid_gate_ready().await?;
        let extra = safe_extra_duration(duration_secs, 30.0);
        ios_call_timeout!(self, "drag", self.call_timeout() + extra, |s| s.hid_drag(
            x1,
            y1,
            x2,
            y2,
            duration_secs,
            steps
        ))
    }

    async fn stroke(
        &self,
        points: &[(u16, u16)],
        duration_secs: f64,
        samples: Option<usize>,
    ) -> CoreResult<()> {
        self.ensure_hid_gate_ready().await?;
        let owned: Vec<(u16, u16)> = points.to_vec();
        let single_seg = [agent_iphone_protocol::StrokeSegment {
            points: owned.clone(),
            duration_secs,
            samples,
            after_ms: None,
        }];
        let extra = agent_iphone_protocol::stroke_batch_timeout_extra(&single_seg, 0)
            .max(safe_extra_duration(duration_secs, 30.0));
        ios_call_timeout!(self, "stroke", self.call_timeout() + extra, |s| s
            .hid_stroke(&owned, duration_secs, samples))
    }

    async fn strokes(
        &self,
        strokes: &[agent_iphone_protocol::StrokeSegment],
        gap_ms: u64,
    ) -> CoreResult<usize> {
        self.ensure_hid_gate_ready().await?;
        let owned: Vec<agent_iphone_protocol::StrokeSegment> = strokes.to_vec();
        let extra = agent_iphone_protocol::stroke_batch_timeout_extra(&owned, gap_ms);
        ios_call_timeout!(self, "strokes", self.call_timeout() + extra, |s| s
            .hid_strokes(&owned, gap_ms))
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
        self.ensure_hid_gate_ready().await?;
        let extra = safe_extra_duration(duration_secs, 30.0);
        ios_call_timeout!(self, "pinch", self.call_timeout() + extra, |s| s.hid_pinch(
            cx,
            cy,
            scale,
            rotate_deg,
            duration_secs,
            steps
        ))
    }

    async fn type_text(
        &self,
        text: &str,
        type_method: &str,
        clear: bool,
        submit: bool,
    ) -> CoreResult<String> {
        self.type_text_detailed(text, type_method, clear, submit)
            .await
            .map(|(method, _)| method)
    }

    async fn type_text_detailed(
        &self,
        text: &str,
        type_method: &str,
        clear: bool,
        submit: bool,
    ) -> CoreResult<(String, Option<String>)> {
        // Reserve explicit headroom above `hid_type_text_detailed`'s internal `io_timeout + extra`
        // so the inner timeout fires first and `hid_type_text_detailed` always completes its
        // bounded clipboard restore/clear block (`Deep 3`) before `ios_call_timeout!` cancels it.
        const PASTEBOARD_RESTORE_HEADROOM: Duration = Duration::from_secs(10);
        let extra = Duration::from_millis((text.chars().count() as u64).min(300) * 100);
        let outcome = ios_call_timeout!(
            self,
            "type_text",
            self.call_timeout() + extra + PASTEBOARD_RESTORE_HEADROOM,
            |s| s.hid_type_text_detailed(text, type_method, clear, submit)
        )?;
        Ok((outcome.method_used, outcome.clipboard_restore_warning))
    }

    async fn press_key(&self, key_spec: &str, count: usize) -> CoreResult<()> {
        let extra = Duration::from_millis((count.max(1) as u64).min(200) * 100);
        ios_call_timeout!(self, "press_key", self.call_timeout() + extra, |s| s
            .hid_press_key(key_spec, count))
    }

    async fn press_button(&self, button: HardwareButton, hold_ms: u64) -> CoreResult<()> {
        ios_call!(self, "press_button", |s| s
            .hid_press_button_ms(button, hold_ms))
    }

    async fn keep_awake_pulse(&self) -> CoreResult<()> {
        ios_call_timeout!(self, "keep_awake_pulse", Duration::from_secs(12), |s| s
            .keep_awake_pulse())
    }

    async fn sleep_hid_and_display(&self) -> CoreResult<()> {
        // Never block indefinitely on a hung session during lock release or SIGTERM shutdown,
        // and avoid opening a brand-new tunnel when no session is currently active.
        let guard = match tokio::time::timeout(Duration::from_secs(5), self.session.lock()).await {
            Ok(g) => g,
            Err(_) => {
                return Err(CoreError::Protocol(
                    agent_iphone_protocol::ProtocolError::Timeout(
                        "sleep_hid_and_display timed out waiting for session lock".into(),
                    ),
                ));
            }
        };
        let mut slot = SessionSlotGuard::new(guard);
        let Some(s) = slot.guard.as_mut() else {
            slot.disarm();
            return Ok(());
        };
        let res = tokio::time::timeout(Duration::from_secs(6), s.sleep_hid_and_display()).await;
        match res {
            Ok(proto_res) => {
                slot.disarm();
                Self::handle_session_result(&mut slot.guard, proto_res)
            }
            Err(_) => Err(CoreError::Protocol(
                agent_iphone_protocol::ProtocolError::Timeout(
                    "sleep_hid_and_display timed out after 6.0s (session reset)".into(),
                ),
            )),
        }
    }

    async fn reset_display_stream(&self) -> CoreResult<()> {
        ios_call_timeout!(self, "reset_display_stream", Duration::from_secs(8), |s| s
            .sleep_hid_and_display())
    }

    async fn display_status(&self) -> CoreResult<Value> {
        ios_call!(self, "display_status", |s| s.display_status())
    }

    async fn read_ax(
        &self,
        max_age: Option<Duration>,
        full: bool,
        include_offscreen: bool,
        raw: bool,
    ) -> CoreResult<(u64, AxScreen)> {
        ios_call!(self, "read_ax", |s| s.read_ax_screen(
            max_age,
            full,
            include_offscreen,
            raw
        ))
    }

    async fn probe_ax_fast(
        &self,
        max_age: Option<Duration>,
        timeout: Duration,
    ) -> CoreResult<(u64, AxScreen)> {
        // Give the outer safety-net timeout generous headroom over `timeout` so the inner
        // `read_ax_screen_probe` fires first and returns `ProtocolError::AxTimeout` without
        // arming `SessionSlotGuard` to tear down the healthy CoreDevice tunnel.
        let safety_timeout = timeout + Duration::from_secs(2);
        ios_call_timeout!(self, "probe_ax_fast", safety_timeout, |s| s
            .read_ax_screen_probe(max_age, timeout))
    }

    async fn push_file(
        &self,
        local_path: &Path,
        remote_path: &str,
        domain: FileDomain,
        identifier: Option<&str>,
        transport: FileTransport,
    ) -> CoreResult<u64> {
        let timeout = self.call_timeout().max(Duration::from_secs(90));
        ios_call_timeout!(self, "push_file", timeout, |s| s.push_file(
            local_path,
            remote_path,
            domain,
            identifier,
            transport
        ))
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
        let timeout = self.call_timeout().max(Duration::from_secs(90));
        ios_call_timeout!(self, "pull_file", timeout, |s| s.pull_file(
            remote_path,
            local_path,
            overwrite,
            domain,
            identifier,
            transport
        ))
    }

    async fn syslog_start(&self, pid: Option<u32>) -> CoreResult<SyslogStatus> {
        ios_call!(self, "syslog_start", |s| s.start_syslog(pid))
    }

    async fn syslog_read(&self, filter: &SyslogFilter) -> CoreResult<Vec<SyslogEntry>> {
        let guard = self.session.lock().await;
        if let Some(s) = guard.as_ref() {
            Ok(s.read_syslog(filter).await)
        } else {
            Ok(Vec::new())
        }
    }

    async fn syslog_stop(&self) -> CoreResult<SyslogStatus> {
        let mut guard = self.session.lock().await;
        if let Some(s) = guard.as_mut() {
            Ok(s.stop_syslog().await)
        } else {
            Ok(SyslogStatus {
                running: false,
                buffered_entries: 0,
                buffered_bytes: 0,
                max_entries: 0,
                max_bytes: 0,
                latest_seq: 0,
                dropped_entries: 0,
            })
        }
    }

    async fn syslog_status(&self) -> CoreResult<SyslogStatus> {
        let guard = self.session.lock().await;
        if let Some(s) = guard.as_ref() {
            Ok(s.syslog_status().await)
        } else {
            Ok(SyslogStatus {
                running: false,
                buffered_entries: 0,
                buffered_bytes: 0,
                max_entries: 0,
                max_bytes: 0,
                latest_seq: 0,
                dropped_entries: 0,
            })
        }
    }

    async fn record_start(
        &self,
        output_path: std::path::PathBuf,
        display_id: i64,
        rotation: u16,
        max_seconds: Option<f64>,
    ) -> CoreResult<RecordingStatus> {
        ios_call!(self, "record_start", |s| s.start_recording(
            output_path,
            display_id,
            rotation,
            max_seconds
        ))
    }

    async fn record_stop(&self) -> CoreResult<RecordingStatus> {
        ios_call_timeout!(self, "record_stop", Duration::from_secs(15), |s| s
            .stop_recording())
    }

    async fn record_status(&self) -> CoreResult<RecordingStatus> {
        let guard = self.session.lock().await;
        if let Some(s) = guard.as_ref() {
            Ok(s.recording_status().await)
        } else {
            Ok(RecordingStatus {
                recording: false,
                output_path: None,
                frames: 0,
                keyframes: 0,
                rtp_packets: 0,
                bytes_written: 0,
                width: None,
                height: None,
                error: None,
            })
        }
    }

    async fn preflight(&self) -> CoreResult<Option<PreflightReport>> {
        let report = ios_call!(self, "preflight", |s| async move {
            Ok::<PreflightReport, agent_iphone_protocol::ProtocolError>(s.preflight_report().await)
        })?;
        Ok(Some(report))
    }

    async fn crashes(&self, udid: Option<&str>, limit: usize) -> CoreResult<Value> {
        self.crashes_filtered(udid, limit, None, false).await
    }

    async fn crashes_filtered(
        &self,
        udid: Option<&str>,
        limit: usize,
        process: Option<&str>,
        include_retired: bool,
    ) -> CoreResult<Value> {
        let effective_limit = limit.max(1);
        let target_udid = udid.map(str::trim).filter(|s| !s.is_empty()).or_else(|| {
            self.config
                .udid
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
        });
        let proc_filter = process
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
        let filter = CrashFilter {
            process: proc_filter,
            limit: Some(effective_limit),
            include_retired,
        };

        // 1. Primary universal path via CoreDevice session (works over Wi-Fi RSD AND USB)
        //    with parsed `.ips` summaries (`exception_type`, `termination_indicator`, `bundle_id`, `os_version`).
        let universal_timeout = self.call_timeout().max(Duration::from_secs(30));
        let universal_res = ios_call_timeout!(self, "crashes", universal_timeout, |s| s
            .list_crashes_universal(&filter, true));
        match universal_res {
            Ok(contents) => {
                let reports: Vec<Value> = contents.iter().map(crash_content_to_json).collect();
                return Ok(serde_json::json!({
                    "ok": true,
                    "udid": target_udid,
                    "source": "universal_coredevice",
                    "count": reports.len(),
                    "limit": effective_limit,
                    "reports": reports,
                }));
            }
            Err(wifi_err)
                if self
                    .config
                    .transport
                    .as_deref()
                    .is_some_and(|t| t.eq_ignore_ascii_case("wifi"))
                    || self.config.wifi_host.is_some()
                    || self.config.tailnet_ip.is_some() =>
            {
                return Err(CoreError::with_details(
                    "CRASH_REPORTS_UNAVAILABLE",
                    format!("Wi-Fi crash report retrieval failed: {wifi_err}"),
                    Some("Verify the Wi-Fi RemotePairing tunnel is reachable and retry with a smaller --limit.".into()),
                    serde_json::json!({ "stage": "universal_coredevice", "udid": target_udid }),
                ));
            }
            Err(_) => {}
        }

        // 2. Fallback: direct USB usbmuxd AFC `/CrashReports` via `agent-iphone-protocol`
        //    with parsed `.ips` summaries for up to `limit.min(10)` entries.
        let timeout = self.call_timeout();
        let max_summary_reads = effective_limit.min(10);
        let fut = async {
            let (resolved_udid, contents) =
                fetch_usb_crash_reports_afc(target_udid, &filter, max_summary_reads)
                    .await
                    .map_err(|e| {
                        CoreError::with_details(
                            "CRASH_REPORTS_UNAVAILABLE",
                            format!("AFC crash report retrieval failed: {e}"),
                            Some("Ensure usbmuxd is running, the iOS device is connected and unlocked, and pairing/trust is valid.".into()),
                            serde_json::json!({ "stage": "afc_fetch", "udid": target_udid }),
                        )
                    })?;
            let reports: Vec<Value> = contents.iter().map(crash_content_to_json).collect();
            Ok::<Value, CoreError>(serde_json::json!({
                "ok": true,
                "udid": resolved_udid,
                "source": "afc",
                "count": reports.len(),
                "limit": effective_limit,
                "reports": reports,
            }))
        };
        tokio::time::timeout(timeout, fut).await.map_err(|_| {
            CoreError::with_details(
                "CRASH_REPORTS_UNAVAILABLE",
                format!(
                    "AFC crash report retrieval timed out after {:.1}s",
                    timeout.as_secs_f64()
                ),
                None,
                serde_json::json!({ "stage": "timeout", "udid": target_udid }),
            )
        })?
    }

    fn tunnel_generation(&self) -> u64 {
        self.tunnel_generation.load(Ordering::SeqCst)
    }

    async fn live_stream_health(&self) -> CoreResult<Option<StreamHealth>> {
        let guard = self.session.lock().await;
        if let Some(s) = guard.as_ref() {
            Ok(s.live_stream_health().await)
        } else {
            Ok(None)
        }
    }

    async fn subscribe_hevc_stream(
        &self,
    ) -> CoreResult<
        Option<(
            Option<LiveHevcFrame>,
            tokio::sync::broadcast::Receiver<LiveHevcFrame>,
        )>,
    > {
        match ios_call!(self, "subscribe_hevc_stream", |s| s.subscribe_hevc_stream()) {
            Ok(pair) => Ok(Some(pair)),
            Err(CoreError::Protocol(agent_iphone_protocol::ProtocolError::Unsupported(_))) => {
                Ok(None)
            }
            Err(err) => Err(err),
        }
    }

    async fn subscribe_audio_stream(
        &self,
    ) -> CoreResult<Option<tokio::sync::broadcast::Receiver<LiveAudioPacket>>> {
        match ios_call!(self, "subscribe_audio_stream", |s| s
            .subscribe_audio_stream())
        {
            Ok(rx) => Ok(Some(rx)),
            Err(CoreError::Protocol(agent_iphone_protocol::ProtocolError::Unsupported(_))) => {
                Ok(None)
            }
            Err(err) => Err(err),
        }
    }

    async fn webview_list(&self) -> CoreResult<(Vec<WebInspectorApp>, Vec<WebViewTarget>)> {
        ios_call!(self, "webview_list", |s| s.webview_targets())
    }

    async fn webview_eval(
        &self,
        app_id: Option<&str>,
        page_id: Option<u64>,
        expression: &str,
        await_promise: bool,
    ) -> CoreResult<CdpEvalResult> {
        ios_call!(self, "webview_eval", |s| s.webview_eval(
            app_id,
            page_id,
            expression,
            await_promise
        ))
    }

    async fn webview_inspect_rich(
        &self,
        mode: &str,
        bundle_id: Option<&str>,
        arg: Option<&str>,
        collect_ms: u64,
    ) -> CoreResult<Value> {
        let extra = Duration::from_millis(collect_ms.clamp(50, 30_000)) + Duration::from_secs(10);
        let timeout = self.call_timeout().max(extra);
        ios_call_timeout!(self, "webview_inspect_rich", timeout, |s| s
            .webview_inspect_rich(mode, bundle_id, arg, collect_ms))
    }

    async fn resolve_url_bundle(
        &self,
        url: &str,
        explicit_bundle_id: Option<&str>,
    ) -> CoreResult<Option<String>> {
        let called = ios_call!(self, "resolve_url_bundle", |s| s
            .resolve_url_bundle(url, explicit_bundle_id));
        match called {
            Ok(opt) => Ok(opt),
            Err(err) => Err(self.explain_timeout(err, "resolve_url_bundle").await),
        }
    }

    async fn open_url(&self, url: &str, bundle_id: Option<&str>) -> CoreResult<(String, u32)> {
        let called = ios_call!(self, "open_url", |s| s.open_url(url, bundle_id));
        match called {
            Ok(pair) => Ok(pair),
            Err(err) => Err(self.explain_timeout(err, "open_url").await),
        }
    }

    async fn install_app(&self, local_path: &Path, upgrade: bool) -> CoreResult<Value> {
        let timeout = self.call_timeout().max(Duration::from_secs(180));
        let summary = ios_call_timeout!(self, "install_app", timeout, |s| s
            .install_app(local_path, upgrade))?;
        Ok(serde_json::to_value(summary)?)
    }

    async fn uninstall_app(&self, bundle_id: &str) -> CoreResult<()> {
        let timeout = self.call_timeout().max(Duration::from_secs(60));
        ios_call_timeout!(self, "uninstall_app", timeout, |s| s
            .uninstall_app(bundle_id))
    }

    async fn get_appearance(&self) -> CoreResult<String> {
        ios_call!(self, "get_appearance", |s| s.get_appearance())
    }

    async fn set_appearance(&self, style: &str) -> CoreResult<String> {
        ios_call!(self, "set_appearance", |s| s.set_appearance(style))
    }

    async fn set_reduce_motion(&self, enabled: bool) -> CoreResult<()> {
        ios_call!(self, "set_reduce_motion", |s| s.set_reduce_motion(enabled))
    }

    async fn set_text_size(&self, size: &str) -> CoreResult<()> {
        ios_call!(self, "set_text_size", |s| s.set_text_size(size))
    }

    async fn set_location(&self, latitude: f64, longitude: f64) -> CoreResult<()> {
        validate_coordinates(latitude, longitude)?;
        ios_call!(self, "set_location", |s| s
            .set_simulated_location(latitude, longitude))
    }

    async fn clear_location(&self) -> CoreResult<()> {
        ios_call!(self, "clear_location", |s| s.clear_simulated_location())
    }

    async fn list_location_scenarios(&self) -> CoreResult<Vec<String>> {
        ios_call!(self, "list_location_scenarios", |s| s
            .list_location_scenarios())
    }

    async fn list_files(
        &self,
        domain: FileDomain,
        identifier: Option<&str>,
        remote_path: &str,
    ) -> CoreResult<Vec<String>> {
        ios_call!(self, "list_files", |s| s.list_files(
            domain,
            identifier,
            remote_path
        ))
    }

    async fn capture_traffic(
        &self,
        duration: Duration,
        max_packets: usize,
        pcap_path: Option<&Path>,
        process_filter: Option<&str>,
    ) -> CoreResult<Value> {
        let timeout = self.call_timeout() + duration + Duration::from_secs(10);
        let report = ios_call_timeout!(self, "capture_traffic", timeout, |s| s.capture_traffic(
            duration,
            max_packets,
            pcap_path,
            process_filter
        ))?;
        Ok(serde_json::to_value(report)?)
    }

    async fn mounted_cryptexes(&self) -> CoreResult<Vec<(String, String)>> {
        self.mounted_cryptexes_impl().await
    }

    async fn install_cryptex_ddi_dir(&self, restore_dir: &Path) -> CoreResult<(String, String)> {
        self.install_cryptex_ddi_dir_impl(restore_dir.to_path_buf())
            .await
    }

    async fn install_personalized_ddi_dir(&self, restore_dir: &Path) -> CoreResult<()> {
        let dir = restore_dir.to_path_buf();
        let timeout = self.call_timeout() + Duration::from_secs(120);
        ios_call_timeout!(self, "install_personalized_ddi_dir", timeout, |s| {
            s.install_personalized_ddi_dir(&dir)
        })
    }

    async fn live_activities(&self) -> CoreResult<Vec<LiveActivityInfo>> {
        ios_call!(self, "live_activities", |s| s.live_activities())
    }

    async fn subscribe_push_events(
        &self,
    ) -> Option<tokio::sync::broadcast::Receiver<DarwinPushEvent>> {
        let guard = self.session.lock().await;
        guard.as_ref().map(|s| s.subscribe_darwin_push())
    }

    async fn get_clipboard(&self) -> CoreResult<ClipboardContent> {
        ios_call!(self, "get_clipboard", |s| s.get_clipboard())
    }

    async fn set_clipboard_text(&self, text: &str) -> CoreResult<Value> {
        let text_owned = text.to_string();
        let receipt = ios_call!(self, "set_clipboard_text", |s| s
            .set_clipboard_text(&text_owned))?;
        Ok(serde_json::json!({
            "localOnly": true,
            "verified": receipt.matched,
            "bytes": text.len(),
            "uti": "public.utf8-plain-text",
            "receipt": receipt,
        }))
    }

    async fn set_clipboard_image(&self, bytes: &[u8], uti: &str) -> CoreResult<Value> {
        let bytes_owned = bytes.to_vec();
        let uti_owned = uti.to_string();
        let receipt = ios_call!(self, "set_clipboard_image", |s| s
            .set_clipboard_image(&bytes_owned, &uti_owned))?;
        Ok(serde_json::json!({
            "localOnly": true,
            "verified": receipt.observed_utis.iter().any(|u| u == uti),
            "bytes": bytes.len(),
            "uti": uti,
            "receipt": receipt,
        }))
    }

    async fn ax_perform_action(
        &self,
        key: Option<ObjKey>,
        _element_id: Option<&str>,
        _label: Option<&str>,
        action: AxAction,
    ) -> CoreResult<Value> {
        let key = key.ok_or_else(|| {
            CoreError::coded(
                "AX_KEY_UNAVAILABLE",
                "Target AX element does not have a live RemoteAX ObjKey; re-read the screen or fall back to coordinate tap.",
            )
        })?;
        let answer = ios_call!(self, "ax_perform_action", |s| s
            .ax_perform_action(key, action, None))?;
        match answer {
            None => Err(CoreError::with_hint(
                "AX_ACTION_TIMEOUT",
                format!(
                    "RemoteAX action {action:?} received no answer from iOS before timeout; the UI may not have responded."
                ),
                "Re-read the screen to check state, or fall back to coordinate `tap`.",
            )),
            Some(agent_iphone_protocol::KaValue::Bool(false)) => Err(CoreError::with_hint(
                "AX_ACTION_REJECTED",
                format!(
                    "Target accessibility element rejected native AX action {action:?} (iOS returned false)."
                ),
                "Use HID `tap` or inspect the element's traits/actions.",
            )),
            Some(val) => Ok(serde_json::json!({
                "method": "remote_ax",
                "action": format!("{action:?}"),
                "accepted": true,
                "answer": format!("{val:?}"),
            })),
        }
    }
}

/// Recorded mock action for deterministic verification in tests.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecordedAction {
    pub kind: String,
    pub detail: Value,
}

fn safe_extra_duration(secs: f64, max_secs: f64) -> Duration {
    if secs.is_finite() {
        Duration::from_secs_f64(secs.clamp(0.0, max_secs))
    } else {
        Duration::ZERO
    }
}

/// Deterministic in-memory mock backend for CI, unit tests, and `--mock` CLI dry-runs.
pub struct MockPhoneBackend {
    pub actions: Arc<Mutex<Vec<RecordedAction>>>,
    pub screen_color: Arc<Mutex<[u8; 3]>>,
    pub ax_screen: Arc<Mutex<AxScreen>>,
    pub locked: Arc<Mutex<Option<bool>>>,
    pub process_bundle_ids: Arc<Mutex<HashMap<u32, String>>>,
    pub crash_reports: Arc<Mutex<Option<Vec<CrashReportEntry>>>>,
    pub screenshot_count: Arc<AtomicUsize>,
    pub status_count: Arc<AtomicUsize>,
    pub mock_stream_health: Arc<Mutex<Option<StreamHealth>>>,
    pub mock_hevc_enabled: Arc<std::sync::atomic::AtomicBool>,
    pub mock_hevc_keyframe: Arc<std::sync::Mutex<Option<LiveHevcFrame>>>,
    pub mock_hevc_tx: tokio::sync::broadcast::Sender<LiveHevcFrame>,
    pub mock_audio_enabled: Arc<std::sync::atomic::AtomicBool>,
    pub mock_audio_tx: tokio::sync::broadcast::Sender<LiveAudioPacket>,
    pub mock_appearance: Arc<Mutex<String>>,
    pub mock_reduce_motion: Arc<Mutex<bool>>,
    pub mock_text_size: Arc<Mutex<String>>,
    pub mock_location: Arc<Mutex<Option<(f64, f64)>>>,
    pub custom_url_schemes: Arc<Mutex<HashMap<String, String>>>,
    pub mock_push_tx: tokio::sync::broadcast::Sender<DarwinPushEvent>,
    pub clipboard_restore_warning: Arc<Mutex<Option<String>>>,
    pub mock_clipboard: Arc<Mutex<ClipboardContent>>,
}

impl Default for MockPhoneBackend {
    fn default() -> Self {
        let default_ax = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: vec![AxAppInfo {
                name: Some("Settings".to_string()),
                pid: 1001,
                bundle_id: Some("com.apple.Preferences".to_string()),
            }],
            elements: vec![
                AxElement {
                    id: "app00001".to_string(),
                    role: "application".to_string(),
                    label: Some("Settings".to_string()),
                    value: None,
                    identifier: Some("com.apple.Preferences".to_string()),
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
                    depth: 0,
                    pid: 1001,
                    app_pid: None,
                    on_screen: true,
                    raw: None,
                    key: None,
                },
                AxElement {
                    id: "btn00001".to_string(),
                    role: "button".to_string(),
                    label: Some("General".to_string()),
                    value: None,
                    identifier: Some("GENERAL_ROW".to_string()),
                    hint: Some("Opens general settings".to_string()),
                    frame: Some(AxRect {
                        x: 16.0,
                        y: 200.0,
                        w: 361.0,
                        h: 44.0,
                    }),
                    traits: vec!["button".to_string()],
                    enabled: true,
                    selected: false,
                    focused: false,
                    parent: Some("app00001".to_string()),
                    depth: 1,
                    pid: 1001,
                    app_pid: None,
                    on_screen: true,
                    raw: None,
                    key: None,
                },
                AxElement {
                    id: "btn00002".to_string(),
                    role: "button".to_string(),
                    label: Some("Wi-Fi, HomeNet".to_string()),
                    value: Some("HomeNet".to_string()),
                    identifier: Some("WIFI_ROW".to_string()),
                    hint: None,
                    frame: Some(AxRect {
                        x: 16.0,
                        y: 150.0,
                        w: 361.0,
                        h: 44.0,
                    }),
                    traits: vec!["button".to_string()],
                    enabled: true,
                    selected: false,
                    focused: false,
                    parent: Some("app00001".to_string()),
                    depth: 1,
                    pid: 1001,
                    app_pid: None,
                    on_screen: true,
                    raw: None,
                    key: None,
                },
            ],
            element_count: 3,
        };
        Self {
            actions: Arc::new(Mutex::new(Vec::new())),
            screen_color: Arc::new(Mutex::new([235, 238, 245])),
            ax_screen: Arc::new(Mutex::new(default_ax)),
            locked: Arc::new(Mutex::new(Some(false))),
            process_bundle_ids: Arc::new(Mutex::new(HashMap::new())),
            // Deterministic sample crash reports so `crashes` is exercisable offline.
            crash_reports: Arc::new(Mutex::new(Some(vec![
                CrashReportEntry {
                    name: "MockSettings-2026-12-08-221455.ips".to_string(),
                    path: "/var/mobile/Library/Logs/CrashReporter/MockSettings-2026-12-08-221455.ips"
                        .to_string(),
                    size_bytes: Some(18_432),
                    modified_at: Some("2026-12-08T22:14:55Z".to_string()),
                    process_name: Some("Settings".to_string()),
                    is_ips: true,
                },
                CrashReportEntry {
                    name: "MockCalculator-2026-12-08-190321.ips".to_string(),
                    path: "/var/mobile/Library/Logs/CrashReporter/MockCalculator-2026-12-08-190321.ips"
                        .to_string(),
                    size_bytes: Some(9_216),
                    modified_at: Some("2026-12-08T19:03:21Z".to_string()),
                    process_name: Some("Calculator".to_string()),
                    is_ips: true,
                },
            ]))),
            screenshot_count: Arc::new(AtomicUsize::new(0)),
            status_count: Arc::new(AtomicUsize::new(0)),
            mock_stream_health: Arc::new(Mutex::new(None)),
            mock_hevc_enabled: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            mock_hevc_keyframe: Arc::new(std::sync::Mutex::new(None)),
            mock_hevc_tx: tokio::sync::broadcast::channel(32).0,
            mock_audio_enabled: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            mock_audio_tx: tokio::sync::broadcast::channel(256).0,
            mock_appearance: Arc::new(Mutex::new("light".to_string())),
            mock_reduce_motion: Arc::new(Mutex::new(false)),
            mock_text_size: Arc::new(Mutex::new("large".to_string())),
            mock_location: Arc::new(Mutex::new(None)),
            custom_url_schemes: Arc::new(Mutex::new(HashMap::new())),
            mock_push_tx: tokio::sync::broadcast::channel(64).0,
            clipboard_restore_warning: Arc::new(Mutex::new(None)),
            mock_clipboard: Arc::new(Mutex::new(ClipboardContent::default())),
        }
    }
}

impl MockPhoneBackend {
    /// Emit a synthetic [`DarwinPushEvent`] to wake zero-poll waiters or MCP subscribers in tests.
    pub fn emit_mock_push(&self, ev: DarwinPushEvent) {
        let _ = self.mock_push_tx.send(ev);
    }

    async fn record(&self, kind: &str, detail: Value) {
        self.actions.lock().await.push(RecordedAction {
            kind: kind.to_string(),
            detail,
        });
    }

    async fn ensure_unlocked(&self) -> CoreResult<()> {
        if *self.locked.lock().await == Some(true) {
            return Err(CoreError::coded(
                "DEVICE_LOCKED",
                "Mock iPhone is locked; unlock before sending HID input.",
            ));
        }
        Ok(())
    }
}

#[async_trait]
impl PhoneBackend for MockPhoneBackend {
    fn platform(&self) -> &'static str {
        "mock"
    }

    fn is_mock(&self) -> bool {
        true
    }

    fn known_udid(&self) -> Option<String> {
        Some("MOCK-00008140-0000000000000001".to_string())
    }

    async fn list_devices(&self) -> CoreResult<Vec<DiscoveredDevice>> {
        Ok(vec![DiscoveredDevice {
            udid: "MOCK-00008140-0000000000000001".to_string(),
            connection_type: "Mock".to_string(),
            transport: TransportKind::Mock,
            name: Some("Mock iPhone 16 Pro".to_string()),
            product_type: Some("iPhone17,1".to_string()),
            ios_version: Some("27.3".to_string()),
            address: None,
            port: None,
            paired: true,
        }])
    }

    async fn list_devices_with_mdns(
        &self,
        include_mdns: bool,
    ) -> CoreResult<(Vec<DiscoveredDevice>, Vec<DiscoveredWifiService>)> {
        let devs = self.list_devices().await?;
        let mdns = if include_mdns {
            vec![DiscoveredWifiService {
                service_kind: WifiServiceKind::RemotePairing,
                instance_name: "MOCK-00008140-0000000000000001._remotepairing._tcp.local."
                    .to_string(),
                host_target: Some("Mock-iPhone.local.".to_string()),
                port: Some(49152),
                ipv4_addrs: vec![std::net::Ipv4Addr::new(192, 168, 0, 14)],
                ipv6_addrs: Vec::new(),
                txt: BTreeMap::new(),
                auth_tag: Some("mock-auth-tag".to_string()),
                mac_address: None,
                device_id: Some("MOCK-00008140-0000000000000001".to_string()),
            }]
        } else {
            Vec::new()
        };
        Ok((devs, mdns))
    }

    async fn status(&self) -> CoreResult<PhysicalDeviceInfo> {
        self.status_count.fetch_add(1, Ordering::Relaxed);
        let locked = *self.locked.lock().await;
        Ok(PhysicalDeviceInfo {
            connected: true,
            udid: "MOCK-00008140-0000000000000001".to_string(),
            device_name: Some("Mock iPhone 16 Pro".to_string()),
            product_type: Some("iPhone17,1".to_string()),
            device_class: DeviceClass::IPhone,
            ios_version: Some("27.3".to_string()),
            build_version: Some("24E5194c".to_string()),
            transport: TransportKind::Mock,
            screen_width: Some(1179),
            screen_height: Some(2556),
            point_width: Some(393),
            point_height: Some(852),
            scale: Some(3.0),
            orientation: Orientation::Portrait,
            locked,
            lock_state_source: Some("mock".to_string()),
            warnings: vec![],
            developer_mode_enabled: Some(true),
            ddi_mounted: Some(true),
            rsd_services: vec![
                "com.apple.coredevice.deviceinfo".into(),
                "com.apple.coredevice.screencaptureservice".into(),
                "com.apple.accessibility.axAuditDaemon.remoteAXService".into(),
            ],
        })
    }

    async fn screenshot(&self, jpeg: bool) -> CoreResult<Vec<u8>> {
        self.screenshot_count.fetch_add(1, Ordering::Relaxed);
        let color = *self.screen_color.lock().await;
        let img = RgbImage::from_pixel(393, 852, Rgb(color));
        let mut cur = Cursor::new(Vec::new());
        img.write_to(
            &mut cur,
            if jpeg {
                ImageFormat::Jpeg
            } else {
                ImageFormat::Png
            },
        )
        .map_err(|e| crate::error::CoreError::Vision(e.into()))?;
        Ok(cur.into_inner())
    }

    async fn list_apps(
        &self,
        _include_hidden: bool,
        _include_internal: bool,
        query: Option<&str>,
    ) -> CoreResult<Vec<AppInfoEntry>> {
        let all = vec![
            AppInfoEntry {
                bundle_id: "com.apple.Preferences".into(),
                name: "Settings".into(),
                version: Some("1.0".into()),
                bundle_version: Some("1".into()),
                is_removable: false,
                is_first_party: true,
                is_developer_app: false,
                is_hidden: false,
                is_internal: false,
            },
            AppInfoEntry {
                bundle_id: "com.apple.calculator".into(),
                name: "Calculator".into(),
                version: Some("1.0".into()),
                bundle_version: Some("1".into()),
                is_removable: true,
                is_first_party: true,
                is_developer_app: false,
                is_hidden: false,
                is_internal: false,
            },
        ];
        Ok(match query {
            Some(q) if !q.is_empty() => {
                let low = q.to_ascii_lowercase();
                all.into_iter()
                    .filter(|a| {
                        a.name.to_ascii_lowercase().contains(&low)
                            || a.bundle_id.to_ascii_lowercase().contains(&low)
                    })
                    .collect()
            }
            _ => all,
        })
    }

    async fn resolve_process_bundle_ids(&self, pids: &[u32]) -> CoreResult<HashMap<u32, String>> {
        let map = self.process_bundle_ids.lock().await;
        Ok(pids
            .iter()
            .filter_map(|pid| map.get(pid).map(|bid| (*pid, bid.clone())))
            .collect())
    }

    async fn launch_app(
        &self,
        bundle_id: &str,
        arguments: &[String],
        _kill_existing: bool,
        _environment: Option<&HashMap<String, String>>,
    ) -> CoreResult<u32> {
        self.record(
            "launch_app",
            serde_json::json!({ "bundle_id": bundle_id, "arguments": arguments }),
        )
        .await;
        Ok(4242)
    }

    async fn terminate_app(&self, bundle_id: &str) -> CoreResult<Vec<u32>> {
        self.record(
            "terminate_app",
            serde_json::json!({ "bundle_id": bundle_id }),
        )
        .await;
        Ok(vec![4242])
    }

    async fn icons(&self) -> CoreResult<Vec<IconEntry>> {
        Ok(vec![IconEntry {
            page: 0,
            slot: 0,
            kind: "app".into(),
            bundle_id: Some("com.apple.Preferences".into()),
            name: Some("Settings".into()),
            children: vec![],
        }])
    }

    async fn rotate(&self, direction: &str) -> CoreResult<String> {
        self.record("rotate", serde_json::json!({ "direction": direction }))
            .await;
        Ok(direction.to_string())
    }

    async fn tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
        self.ensure_unlocked().await?;
        self.record(
            "tap",
            serde_json::json!({ "hx": hx, "hy": hy, "hold": DEFAULT_TAP_HOLD_SECS }),
        )
        .await;
        Ok(())
    }

    async fn tap_with_hold(&self, hx: u16, hy: u16, hold_secs: f64) -> CoreResult<()> {
        self.ensure_unlocked().await?;
        self.record(
            "tap",
            serde_json::json!({ "hx": hx, "hy": hy, "hold": hold_secs }),
        )
        .await;
        Ok(())
    }

    async fn double_tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
        self.ensure_unlocked().await?;
        self.record("double_tap", serde_json::json!({ "hx": hx, "hy": hy }))
            .await;
        Ok(())
    }

    async fn long_press(&self, hx: u16, hy: u16, hold_secs: f64) -> CoreResult<()> {
        self.ensure_unlocked().await?;
        self.record(
            "long_press",
            serde_json::json!({ "hx": hx, "hy": hy, "hold": hold_secs }),
        )
        .await;
        Ok(())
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
        self.ensure_unlocked().await?;
        self.record(
            "drag",
            serde_json::json!({ "x1": x1, "y1": y1, "x2": x2, "y2": y2, "duration": duration_secs, "steps": steps }),
        )
        .await;
        {
            let mut scr = self.ax_screen.lock().await;
            let pw = scr.width.max(1.0);
            let ph = scr.height.max(1.0);
            let pt_y1 = (f64::from(y1) / 65535.0) * ph;
            let pt_x2 = (f64::from(x2) / 65535.0) * pw;
            for el in &mut scr.elements {
                if el.role == "slider"
                    && let Some(f) = el.frame
                    && pt_y1 >= f.y - 12.0
                    && pt_y1 <= f.y + f.h + 12.0
                    && f.w > 1.0
                {
                    let ratio = ((pt_x2 - f.x) / f.w).clamp(0.0, 1.0);
                    el.value = Some(format!("{:.0}%", ratio * 100.0));
                }
            }
        }
        Ok(())
    }

    async fn stroke(
        &self,
        points: &[(u16, u16)],
        duration_secs: f64,
        samples: Option<usize>,
    ) -> CoreResult<()> {
        self.ensure_unlocked().await?;
        self.record(
            "stroke",
            serde_json::json!({
                "points": points,
                "point_count": points.len(),
                "duration": duration_secs,
                "samples": samples,
            }),
        )
        .await;
        Ok(())
    }

    async fn strokes(
        &self,
        strokes: &[agent_iphone_protocol::StrokeSegment],
        gap_ms: u64,
    ) -> CoreResult<usize> {
        self.ensure_unlocked().await?;
        self.record(
            "strokes",
            serde_json::json!({
                "stroke_count": strokes.len(),
                "total_points": strokes.iter().map(|s| s.points.len()).sum::<usize>(),
                "gap_ms": gap_ms,
            }),
        )
        .await;
        Ok(strokes.len())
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
        self.ensure_unlocked().await?;
        self.record(
            "pinch",
            serde_json::json!({ "cx": cx, "cy": cy, "scale": scale, "rotate_deg": rotate_deg, "duration": duration_secs, "steps": steps }),
        )
        .await;
        Ok(())
    }

    async fn type_text(
        &self,
        text: &str,
        type_method: &str,
        clear: bool,
        submit: bool,
    ) -> CoreResult<String> {
        self.ensure_unlocked().await?;
        self.record(
            "type_text",
            serde_json::json!({ "text": text, "type_method": type_method, "clear": clear, "submit": submit }),
        )
        .await;
        // Mirror the real backend's answer: `auto` and `pasteboard` go through the
        // clipboard, only an explicit `hid` uses scancodes.
        let method = if type_method.eq_ignore_ascii_case("hid") {
            "hid"
        } else {
            "pasteboard"
        };
        Ok(method.to_string())
    }

    async fn type_text_detailed(
        &self,
        text: &str,
        type_method: &str,
        clear: bool,
        submit: bool,
    ) -> CoreResult<(String, Option<String>)> {
        let method = self.type_text(text, type_method, clear, submit).await?;
        let warn = self.clipboard_restore_warning.lock().await.clone();
        Ok((method, warn))
    }

    async fn press_key(&self, key_spec: &str, count: usize) -> CoreResult<()> {
        self.ensure_unlocked().await?;
        self.record(
            "press_key",
            serde_json::json!({ "key": key_spec, "count": count }),
        )
        .await;
        Ok(())
    }

    async fn press_button(&self, button: HardwareButton, hold_ms: u64) -> CoreResult<()> {
        if !matches!(button, HardwareButton::Lock) {
            self.ensure_unlocked().await?;
        }
        self.record(
            "press_button",
            serde_json::json!({ "button": format!("{button:?}"), "hold_ms": hold_ms }),
        )
        .await;
        Ok(())
    }

    async fn keep_awake_pulse(&self) -> CoreResult<()> {
        self.record("keep_awake_pulse", serde_json::json!({})).await;
        Ok(())
    }

    async fn sleep_hid_and_display(&self) -> CoreResult<()> {
        self.record("sleep_hid_and_display", serde_json::json!({}))
            .await;
        Ok(())
    }

    async fn reset_display_stream(&self) -> CoreResult<()> {
        self.record("reset_display_stream", serde_json::json!({}))
            .await;
        self.record("sleep_hid_and_display", serde_json::json!({}))
            .await;
        Ok(())
    }

    async fn display_status(&self) -> CoreResult<Value> {
        Ok(serde_json::json!({ "active": false, "mock": true }))
    }

    async fn read_ax(
        &self,
        _max_age: Option<Duration>,
        _full: bool,
        _include_offscreen: bool,
        _raw: bool,
    ) -> CoreResult<(u64, AxScreen)> {
        Ok((1, self.ax_screen.lock().await.clone()))
    }

    async fn push_file(
        &self,
        local_path: &Path,
        remote_path: &str,
        _domain: FileDomain,
        _identifier: Option<&str>,
        _transport: FileTransport,
    ) -> CoreResult<u64> {
        let sz = std::fs::metadata(local_path)?.len();
        self.record(
            "push_file",
            serde_json::json!({ "remote_path": remote_path, "bytes": sz }),
        )
        .await;
        Ok(sz)
    }

    async fn pull_file(
        &self,
        remote_path: &str,
        local_path: &Path,
        _overwrite: bool,
        _domain: FileDomain,
        _identifier: Option<&str>,
        _transport: FileTransport,
    ) -> CoreResult<u64> {
        std::fs::write(local_path, b"mock-file-content")?;
        self.record(
            "pull_file",
            serde_json::json!({ "remote_path": remote_path }),
        )
        .await;
        Ok(17)
    }

    async fn syslog_start(&self, _pid: Option<u32>) -> CoreResult<SyslogStatus> {
        Ok(SyslogStatus {
            running: true,
            buffered_entries: 0,
            buffered_bytes: 0,
            max_entries: 4096,
            max_bytes: 16 * 1024 * 1024,
            latest_seq: 0,
            dropped_entries: 0,
        })
    }

    async fn syslog_read(&self, _filter: &SyslogFilter) -> CoreResult<Vec<SyslogEntry>> {
        Ok(Vec::new())
    }

    async fn syslog_stop(&self) -> CoreResult<SyslogStatus> {
        Ok(SyslogStatus {
            running: false,
            buffered_entries: 0,
            buffered_bytes: 0,
            max_entries: 4096,
            max_bytes: 16 * 1024 * 1024,
            latest_seq: 0,
            dropped_entries: 0,
        })
    }

    async fn syslog_status(&self) -> CoreResult<SyslogStatus> {
        self.syslog_stop().await
    }

    async fn record_start(
        &self,
        output_path: std::path::PathBuf,
        _display_id: i64,
        _rotation: u16,
        _max_seconds: Option<f64>,
    ) -> CoreResult<RecordingStatus> {
        Ok(RecordingStatus {
            recording: true,
            output_path: Some(output_path),
            frames: 0,
            keyframes: 0,
            rtp_packets: 0,
            bytes_written: 0,
            width: Some(393),
            height: Some(852),
            error: None,
        })
    }

    async fn record_stop(&self) -> CoreResult<RecordingStatus> {
        Ok(RecordingStatus {
            recording: false,
            output_path: None,
            frames: 0,
            keyframes: 0,
            rtp_packets: 0,
            bytes_written: 0,
            width: None,
            height: None,
            error: None,
        })
    }

    async fn record_status(&self) -> CoreResult<RecordingStatus> {
        self.record_stop().await
    }

    async fn live_stream_health(&self) -> CoreResult<Option<StreamHealth>> {
        Ok(self.mock_stream_health.lock().await.clone())
    }

    async fn subscribe_hevc_stream(
        &self,
    ) -> CoreResult<
        Option<(
            Option<LiveHevcFrame>,
            tokio::sync::broadcast::Receiver<LiveHevcFrame>,
        )>,
    > {
        if self.mock_hevc_enabled.load(Ordering::Acquire) {
            let kf = self.mock_hevc_keyframe.lock().ok().and_then(|g| g.clone());
            Ok(Some((kf, self.mock_hevc_tx.subscribe())))
        } else {
            Ok(None)
        }
    }

    async fn subscribe_audio_stream(
        &self,
    ) -> CoreResult<Option<tokio::sync::broadcast::Receiver<LiveAudioPacket>>> {
        if self.mock_audio_enabled.load(Ordering::Acquire) {
            Ok(Some(self.mock_audio_tx.subscribe()))
        } else {
            Ok(None)
        }
    }

    async fn crashes(&self, udid: Option<&str>, limit: usize) -> CoreResult<Value> {
        let guard = self.crash_reports.lock().await;
        match guard.as_ref() {
            Some(list) => {
                let effective_limit = limit.max(1);
                let reports: Vec<CrashReportEntry> =
                    list.iter().take(effective_limit).cloned().collect();
                Ok(serde_json::json!({
                    "ok": true,
                    "udid": udid.unwrap_or("MOCK-00008140-0000000000000001"),
                    "source": "mock_afc",
                    "count": reports.len(),
                    "limit": effective_limit,
                    "reports": reports,
                }))
            }
            None => Err(CoreError::with_details(
                "CRASH_REPORTS_UNAVAILABLE",
                "No AFC crash report store configured on mock backend.",
                Some(
                    "Populate MockPhoneBackend::crash_reports or connect a physical iOS device."
                        .into(),
                ),
                serde_json::json!({
                    "udid": udid.unwrap_or("MOCK-00008140-0000000000000001"),
                    "platform": "mock",
                }),
            )),
        }
    }

    async fn preflight(&self) -> CoreResult<Option<PreflightReport>> {
        let mut rsd_services = BTreeMap::new();
        for (name, port, feats) in [
            (RSD_SVC_REMOTE_AX, 50001, vec![]),
            (
                RSD_SVC_DISPLAY,
                50002,
                vec![RSD_FEAT_START_MEDIA_STREAM.to_owned()],
            ),
            (
                RSD_SVC_UNIVERSAL_HID,
                50003,
                vec![RSD_FEAT_UNIVERSAL_HID.to_owned()],
            ),
            (
                RSD_SVC_PASTEBOARD,
                50004,
                vec![RSD_FEAT_PASTEBOARD.to_owned()],
            ),
            (
                RSD_SVC_APP_SERVICE,
                50005,
                vec![RSD_FEAT_LAUNCH_APP.to_owned()],
            ),
        ] {
            rsd_services.insert(
                name.to_owned(),
                RsdServiceEntry {
                    service_name: name.to_owned(),
                    port,
                    uses_remote_xpc: true,
                    features: feats,
                },
            );
        }
        let report = evaluate_preflight(&PreflightSnapshot {
            device_id: "MOCK-UDID-0001".to_owned(),
            reachable: true,
            paired_and_trusted: true,
            os_version: Some("27.2.1".to_owned()),
            developer_mode_enabled: Some(true),
            ddi_mounted: true,
            mounted_ddi_build_before: Some("27B52".to_owned()),
            mounted_ddi_build_after: Some("27B52".to_owned()),
            remount_owner: None,
            cryptex_install_timed_out: false,
            rsd_services,
        });
        Ok(Some(report))
    }

    fn tunnel_generation(&self) -> u64 {
        1
    }

    async fn webview_list(&self) -> CoreResult<(Vec<WebInspectorApp>, Vec<WebViewTarget>)> {
        let app = WebInspectorApp {
            app_id: "PID:2001".to_string(),
            bundle_id: "com.apple.mobilesafari".to_string(),
            name: "Safari".to_string(),
            is_active: true,
            is_proxy: false,
        };
        let target = WebViewTarget {
            app_id: "PID:2001".to_string(),
            page_id: 1,
            target_id: "PID:2001:1".to_string(),
            title: "Mock Safari Page".to_string(),
            url: "https://example.com/".to_string(),
            target_type: "WIRTypeWebPage".to_string(),
            is_active: true,
        };
        Ok((vec![app], vec![target]))
    }

    async fn webview_eval(
        &self,
        app_id: Option<&str>,
        page_id: Option<u64>,
        expression: &str,
        await_promise: bool,
    ) -> CoreResult<CdpEvalResult> {
        self.record(
            "webview_eval",
            serde_json::json!({
                "app_id": app_id,
                "page_id": page_id,
                "expression": expression,
                "await_promise": await_promise,
            }),
        )
        .await;
        Ok(CdpEvalResult {
            value: serde_json::json!(format!("mock_eval:{expression}")),
            value_type: "string".to_string(),
            was_thrown: false,
            exception_description: None,
        })
    }

    async fn webview_inspect_rich(
        &self,
        mode: &str,
        bundle_id: Option<&str>,
        arg: Option<&str>,
        collect_ms: u64,
    ) -> CoreResult<Value> {
        let normalized = mode.trim().to_ascii_lowercase();
        self.record(
            "webview_inspect_rich",
            serde_json::json!({
                "mode": normalized,
                "bundle_id": bundle_id,
                "arg": arg,
                "collect_ms": collect_ms,
            }),
        )
        .await;
        match normalized.as_str() {
            "dom" => Ok(serde_json::json!({
                "ok": true,
                "mode": "dom",
                "bundle_id": bundle_id.unwrap_or("com.apple.mobilesafari"),
                "selector": arg,
                "html": "<html><body><main>Mock WebView DOM</main></body></html>",
            })),
            "console" => Ok(serde_json::json!({
                "ok": true,
                "mode": "console",
                "bundle_id": bundle_id.unwrap_or("com.apple.mobilesafari"),
                "collect_ms": collect_ms,
                "entries": [
                    { "level": "info", "text": "mock console message" }
                ],
            })),
            "network" => Ok(serde_json::json!({
                "ok": true,
                "mode": "network",
                "bundle_id": bundle_id.unwrap_or("com.apple.mobilesafari"),
                "collect_ms": collect_ms,
                "entries": [
                    { "method": "GET", "url": "https://example.com/api/health", "status": 200 }
                ],
            })),
            other => Err(CoreError::coded(
                "INVALID_PARAMS",
                format!(
                    "unsupported webview inspect mode {other:?}; expected dom, console, or network"
                ),
            )),
        }
    }

    async fn resolve_url_bundle(
        &self,
        url: &str,
        explicit_bundle_id: Option<&str>,
    ) -> CoreResult<Option<String>> {
        validate_url(url)?;
        let schemes = self.custom_url_schemes.lock().await.clone();
        let map_opt = (!schemes.is_empty()).then_some(&schemes);
        Ok(resolve_url_target_app(url, explicit_bundle_id, map_opt)
            .ok()
            .map(|t| t.bundle_id))
    }

    async fn open_url(&self, url: &str, bundle_id: Option<&str>) -> CoreResult<(String, u32)> {
        validate_url(url)?;
        let schemes = self.custom_url_schemes.lock().await.clone();
        let map_opt = (!schemes.is_empty()).then_some(&schemes);
        let resolved_bundle = resolve_url_target_app(url, bundle_id, map_opt)
            .map(|t| t.bundle_id)
            .unwrap_or_else(|_| {
                bundle_id
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("com.apple.mobilesafari")
                    .to_string()
            });
        self.record(
            "open_url",
            serde_json::json!({
                "url": url,
                "bundle_id": resolved_bundle,
            }),
        )
        .await;
        {
            let mut scr = self.ax_screen.lock().await;
            if let Some(first) = scr.apps.first_mut() {
                first.bundle_id = Some(resolved_bundle.clone());
                first.name = Some(resolved_bundle.clone());
            } else {
                scr.apps.push(AxAppInfo {
                    name: Some(resolved_bundle.clone()),
                    pid: 4242,
                    bundle_id: Some(resolved_bundle.clone()),
                });
            }
        }
        Ok((resolved_bundle, 4242))
    }

    async fn install_app(&self, local_path: &Path, upgrade: bool) -> CoreResult<Value> {
        if !local_path.exists() {
            return Err(CoreError::coded(
                "FILE_NOT_FOUND",
                format!("App package path does not exist: {}", local_path.display()),
            ));
        }
        self.record(
            "install_app",
            serde_json::json!({
                "local_path": local_path.to_string_lossy(),
                "upgrade": upgrade,
            }),
        )
        .await;
        Ok(serde_json::json!({
            "ok": true,
            "bundle_id": "com.mock.installed",
            "upgraded": upgrade,
        }))
    }

    async fn uninstall_app(&self, bundle_id: &str) -> CoreResult<()> {
        self.record(
            "uninstall_app",
            serde_json::json!({ "bundle_id": bundle_id }),
        )
        .await;
        Ok(())
    }

    async fn get_appearance(&self) -> CoreResult<String> {
        Ok(self.mock_appearance.lock().await.clone())
    }

    async fn set_appearance(&self, style: &str) -> CoreResult<String> {
        let normalized = style.trim().to_ascii_lowercase();
        if normalized != "light" && normalized != "dark" {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                format!("invalid appearance style {style:?}; expected 'light' or 'dark'"),
            ));
        }
        *self.mock_appearance.lock().await = normalized.clone();
        self.record(
            "set_appearance",
            serde_json::json!({ "appearance": normalized }),
        )
        .await;
        Ok(normalized)
    }

    async fn set_reduce_motion(&self, enabled: bool) -> CoreResult<()> {
        *self.mock_reduce_motion.lock().await = enabled;
        self.record(
            "set_reduce_motion",
            serde_json::json!({ "enabled": enabled }),
        )
        .await;
        Ok(())
    }

    async fn set_text_size(&self, size: &str) -> CoreResult<()> {
        let trimmed = size.trim();
        if trimmed.is_empty() {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                "text size must not be empty",
            ));
        }
        *self.mock_text_size.lock().await = trimmed.to_string();
        self.record("set_text_size", serde_json::json!({ "size": trimmed }))
            .await;
        Ok(())
    }

    async fn set_location(&self, latitude: f64, longitude: f64) -> CoreResult<()> {
        validate_coordinates(latitude, longitude)?;
        *self.mock_location.lock().await = Some((latitude, longitude));
        self.record(
            "set_location",
            serde_json::json!({ "latitude": latitude, "longitude": longitude }),
        )
        .await;
        Ok(())
    }

    async fn clear_location(&self) -> CoreResult<()> {
        *self.mock_location.lock().await = None;
        self.record("clear_location", serde_json::json!({})).await;
        Ok(())
    }

    async fn list_location_scenarios(&self) -> CoreResult<Vec<String>> {
        Ok(vec!["City Run".into(), "Freeway Drive".into()])
    }

    async fn list_files(
        &self,
        domain: FileDomain,
        identifier: Option<&str>,
        remote_path: &str,
    ) -> CoreResult<Vec<String>> {
        self.record(
            "list_files",
            serde_json::json!({
                "domain": domain,
                "identifier": identifier,
                "remote_path": remote_path,
            }),
        )
        .await;
        Ok(vec!["Documents".into(), "Library".into(), "tmp".into()])
    }

    async fn capture_traffic(
        &self,
        duration: Duration,
        max_packets: usize,
        pcap_path: Option<&Path>,
        process_filter: Option<&str>,
    ) -> CoreResult<Value> {
        self.record(
            "capture_traffic",
            serde_json::json!({
                "duration_ms": duration.as_millis() as u64,
                "max_packets": max_packets,
                "pcap_path": pcap_path.map(|p| p.to_string_lossy().into_owned()),
                "process_filter": process_filter,
            }),
        )
        .await;
        if let Some(path) = pcap_path {
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            // Write standard 24-byte libpcap little-endian global header.
            let header: [u8; 24] = [
                0xd4, 0xc3, 0xb2, 0xa1, 0x02, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                0x00, 0x00, 0xff, 0xff, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
            ];
            std::fs::write(path, header)?;
        }
        Ok(serde_json::json!({
            "packetsCaptured": 1,
            "packetsFilteredOut": 0,
            "bytesCaptured": 128,
            "durationMs": duration.as_millis() as u64,
            "pcapPath": pcap_path.map(|p| p.to_string_lossy().into_owned()),
            "dnsQueries": ["api.example.com"],
            "tlsSnis": ["api.example.com"],
            "packets": [
                {
                    "timestampSecs": 1700000000,
                    "timestampMicros": 0,
                    "interface": "en0",
                    "pid": 1001,
                    "process": process_filter.unwrap_or("Safari"),
                    "ipVersion": 4,
                    "srcIp": "192.168.1.10",
                    "dstIp": "93.184.216.34",
                    "protocol": "TCP",
                    "srcPort": 54321,
                    "dstPort": 443,
                    "payloadLen": 128,
                    "tlsSni": "api.example.com"
                }
            ]
        }))
    }

    async fn mounted_cryptexes(&self) -> CoreResult<Vec<(String, String)>> {
        Ok(vec![(
            "com.apple.mobile.DeveloperDiskImage".into(),
            "24E5194c".into(),
        )])
    }

    async fn install_cryptex_ddi_dir(&self, restore_dir: &Path) -> CoreResult<(String, String)> {
        if !restore_dir.exists() {
            return Err(CoreError::coded(
                "FILE_NOT_FOUND",
                format!(
                    "Cryptex restore directory does not exist: {}",
                    restore_dir.display()
                ),
            ));
        }
        self.record(
            "install_cryptex_ddi_dir",
            serde_json::json!({ "restore_dir": restore_dir.to_string_lossy() }),
        )
        .await;
        Ok((
            "com.apple.mobile.DeveloperDiskImage".into(),
            "24E5194c".into(),
        ))
    }

    async fn install_personalized_ddi_dir(&self, restore_dir: &Path) -> CoreResult<()> {
        if !restore_dir.exists() {
            return Err(CoreError::coded(
                "FILE_NOT_FOUND",
                format!(
                    "Personalized DDI restore directory does not exist: {}",
                    restore_dir.display()
                ),
            ));
        }
        self.record(
            "install_personalized_ddi_dir",
            serde_json::json!({ "restore_dir": restore_dir.to_string_lossy() }),
        )
        .await;
        Ok(())
    }

    async fn live_activities(&self) -> CoreResult<Vec<LiveActivityInfo>> {
        let screen = self.ax_screen.lock().await;
        Ok(extract_live_activities(&screen, &[]))
    }

    async fn subscribe_push_events(
        &self,
    ) -> Option<tokio::sync::broadcast::Receiver<DarwinPushEvent>> {
        Some(self.mock_push_tx.subscribe())
    }

    async fn get_clipboard(&self) -> CoreResult<ClipboardContent> {
        self.record("get_clipboard", serde_json::json!({})).await;
        Ok(self.mock_clipboard.lock().await.clone())
    }

    async fn set_clipboard_text(&self, text: &str) -> CoreResult<Value> {
        self.record("set_clipboard_text", serde_json::json!({ "text": text }))
            .await;
        *self.mock_clipboard.lock().await = ClipboardContent::from_plain_text(Some(text.into()));
        Ok(serde_json::json!({
            "localOnly": true,
            "verified": true,
            "bytes": text.len(),
            "uti": "public.utf8-plain-text",
        }))
    }

    async fn set_clipboard_image(&self, bytes: &[u8], uti: &str) -> CoreResult<Value> {
        self.record(
            "set_clipboard_image",
            serde_json::json!({ "bytes": bytes.len(), "uti": uti }),
        )
        .await;
        *self.mock_clipboard.lock().await = ClipboardContent {
            text: None,
            types: vec![uti.to_string()],
            item_count: 1,
            total_bytes: bytes.len(),
            change_count: Some(1),
            has_image: true,
            image_uti: Some(uti.to_string()),
            image_bytes: Some(bytes.len()),
            empty: false,
        };
        Ok(serde_json::json!({
            "localOnly": true,
            "verified": true,
            "bytes": bytes.len(),
            "uti": uti,
        }))
    }

    async fn ax_perform_action(
        &self,
        key: Option<ObjKey>,
        element_id: Option<&str>,
        label: Option<&str>,
        action: AxAction,
    ) -> CoreResult<Value> {
        self.record(
            "ax_perform_action",
            serde_json::json!({
                "has_key": key.is_some(),
                "element_id": element_id,
                "label": label,
                "action": format!("{action:?}"),
            }),
        )
        .await;
        Ok(serde_json::json!({
            "method": "mock_ax",
            "action": format!("{action:?}"),
            "element_id": element_id,
            "label": label,
        }))
    }
}

/// Zero-Xcode iOS 17..=26 WebDriverAgent (WDA) HTTP/1.1 fallback [`PhoneBackend`].
///
/// Communicates directly over pure-Rust `tokio::net::TcpStream` using the request builders
/// in [`agent_iphone_protocol::wda_fallback`].
pub struct WdaHttpBackend {
    config: WdaClientConfig,
    session_id: Mutex<Option<String>>,
    session_create_lock: Mutex<()>,
    point_size: Mutex<(f64, f64)>,
    ax_seq: AtomicU64,
}

impl WdaHttpBackend {
    pub fn new(config: WdaClientConfig) -> Self {
        Self {
            config,
            session_id: Mutex::new(None),
            session_create_lock: Mutex::new(()),
            point_size: Mutex::new((393.0, 852.0)),
            ax_seq: AtomicU64::new(0),
        }
    }

    pub fn from_url(base_url: impl Into<String>) -> CoreResult<Self> {
        let cfg = WdaClientConfig::new(base_url)?;
        Ok(Self::new(cfg))
    }

    pub fn config(&self) -> &WdaClientConfig {
        &self.config
    }

    async fn execute_http(&self, req: &WdaHttpRequest) -> CoreResult<Value> {
        let rest = if let Some(s) = req.url.strip_prefix("http://") {
            s
        } else if req.url.starts_with("https://") {
            return Err(CoreError::coded(
                "WDA_HTTPS_UNSUPPORTED",
                "WdaHttpBackend expects a local http:// WDA forward endpoint (e.g. http://127.0.0.1:8100).",
            ));
        } else {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                format!("Invalid WDA URL {:?}", req.url),
            ));
        };

        let (authority, path_and_query) = match rest.find('/') {
            Some(idx) => (&rest[..idx], &rest[idx..]),
            None => (rest, "/"),
        };
        let host_port = if authority.contains(':') {
            authority.to_string()
        } else {
            format!("{authority}:80")
        };

        let body_bytes = match &req.body {
            Some(v) => serde_json::to_vec(v)?,
            None => Vec::new(),
        };
        let verb = match req.method {
            WdaHttpMethod::Get => "GET",
            WdaHttpMethod::Post => "POST",
            WdaHttpMethod::Delete => "DELETE",
        };

        let raw_resp = tokio::time::timeout(req.timeout, async {
            let mut stream = TcpStream::connect(&host_port).await?;
            let mut wire = format!(
                "{verb} {path_and_query} HTTP/1.1\r\nHost: {authority}\r\nConnection: close\r\n"
            );
            for (k, v) in &req.headers {
                wire.push_str(k);
                wire.push_str(": ");
                wire.push_str(v);
                wire.push_str("\r\n");
            }
            if req.body.is_some() || matches!(req.method, WdaHttpMethod::Post) {
                wire.push_str(&format!("Content-Length: {}\r\n", body_bytes.len()));
            }
            wire.push_str("\r\n");
            stream.write_all(wire.as_bytes()).await?;
            if !body_bytes.is_empty() {
                stream.write_all(&body_bytes).await?;
            }
            stream.flush().await?;
            let mut buf = Vec::with_capacity(16 * 1024);
            stream.read_to_end(&mut buf).await?;
            Ok::<Vec<u8>, std::io::Error>(buf)
        })
        .await
        .map_err(|_| {
            CoreError::coded(
                "WDA_TIMEOUT",
                format!(
                    "WDA HTTP {verb} {} timed out after {:.1}s",
                    req.url,
                    req.timeout.as_secs_f64()
                ),
            )
        })?
        .map_err(|e| {
            CoreError::coded(
                "WDA_CONNECTION_FAILED",
                format!("WDA HTTP {verb} {} failed: {e}", req.url),
            )
        })?;

        let Some(hdr_end) = raw_resp.windows(4).position(|w| w == b"\r\n\r\n") else {
            return Err(CoreError::coded(
                "WDA_PROTOCOL_ERROR",
                "Malformed HTTP response from WDA (missing header terminator)",
            ));
        };
        let hdr_str = String::from_utf8_lossy(&raw_resp[..hdr_end]);
        let mut lines = hdr_str.lines();
        let status_line = lines.next().unwrap_or_default();
        let status_code: u16 = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let is_chunked = lines.any(|l| {
            l.to_ascii_lowercase().starts_with("transfer-encoding:")
                && l.to_ascii_lowercase().contains("chunked")
        });
        let raw_body = &raw_resp[hdr_end + 4..];
        let decoded_body = if is_chunked {
            decode_http_chunked_body(raw_body)
        } else {
            raw_body.to_vec()
        };

        let parsed: Value = if decoded_body.is_empty() {
            serde_json::json!({})
        } else {
            serde_json::from_slice(&decoded_body).map_err(|e| {
                CoreError::coded(
                    "WDA_PROTOCOL_ERROR",
                    format!("Invalid JSON from WDA (HTTP {status_code}): {e}"),
                )
            })?
        };

        if !(200..300).contains(&status_code) {
            let wda_error = parsed
                .get("value")
                .and_then(|v| v.get("error"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            let wda_message = parsed
                .get("value")
                .and_then(|v| v.get("message"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            let msg = match (wda_error.as_deref(), wda_message.as_deref()) {
                (Some(e), Some(m)) if !m.to_ascii_lowercase().contains(&e.to_ascii_lowercase()) => {
                    format!("{e}: {m}")
                }
                (_, Some(m)) => m.to_string(),
                (Some(e), None) => e.to_string(),
                (None, None) => status_line.to_string(),
            };
            let mut details = serde_json::Map::new();
            details.insert("http_status".into(), Value::from(status_code));
            if let Some(e) = wda_error {
                details.insert("wda_error".into(), Value::String(e));
            }
            if let Some(m) = wda_message {
                details.insert("wda_message".into(), Value::String(m));
            }
            return Err(CoreError::with_details(
                "WDA_HTTP_ERROR",
                format!("WDA HTTP {status_code} on {verb} {}: {msg}", req.url),
                None,
                Value::Object(details),
            ));
        }
        Ok(parsed)
    }

    async fn create_session_locked(&self) -> CoreResult<String> {
        let req = build_wda_create_session_request(&self.config, None);
        let resp = self.execute_http(&req).await?;
        let sid = resp
            .get("sessionId")
            .and_then(Value::as_str)
            .or_else(|| {
                resp.get("value")
                    .and_then(|v| v.get("sessionId"))
                    .and_then(Value::as_str)
            })
            .ok_or_else(|| {
                CoreError::coded(
                    "WDA_SESSION_FAILED",
                    "WDA /session response did not include a sessionId",
                )
            })?
            .to_string();
        *self.session_id.lock().await = Some(sid.clone());
        Ok(sid)
    }

    /// Return `(session_id, reused_cached)` using single-flight locking so concurrent
    /// cold callers create only a single WDA session.
    async fn ensure_session_with_origin(&self) -> CoreResult<(String, bool)> {
        if let Some(existing) = self.session_id.lock().await.clone() {
            return Ok((existing, true));
        }
        let _create_guard = self.session_create_lock.lock().await;
        if let Some(existing) = self.session_id.lock().await.clone() {
            return Ok((existing, true));
        }
        let sid = self.create_session_locked().await?;
        Ok((sid, false))
    }

    /// Single-flight compare-and-replace recovery for a stale `session_id`:
    /// acquires `session_create_lock`, clears the cache only if it still holds `stale_sid`,
    /// and reuses a freshly created session if another task already replaced it.
    async fn recreate_session_if_stale(&self, stale_sid: &str) -> CoreResult<String> {
        let _create_guard = self.session_create_lock.lock().await;
        {
            let mut guard = self.session_id.lock().await;
            if guard.as_deref() == Some(stale_sid) {
                *guard = None;
            } else if let Some(fresh) = guard.clone() {
                return Ok(fresh);
            }
        }
        self.create_session_locked().await
    }

    /// Execute a session-scoped WDA HTTP request, automatically invalidating a stale
    /// cached `session_id`, recreating the session once, and retrying once when WDA
    /// explicitly rejects the session before dispatching any input (`404 invalid session id`).
    async fn execute_session_http<F>(&self, build_req: F) -> CoreResult<Value>
    where
        F: Fn(&str) -> CoreResult<WdaHttpRequest>,
    {
        let (sid, reused_cached) = self.ensure_session_with_origin().await?;
        let req = build_req(&sid)?;
        match self.execute_http(&req).await {
            Ok(val) => Ok(val),
            Err(err) if reused_cached && is_wda_invalid_session_error(&err) => {
                debug!(
                    stale_sid = %sid,
                    error = %err,
                    "WDA rejected cached session_id before dispatch; recreating session once"
                );
                let fresh_sid = self.recreate_session_if_stale(&sid).await?;
                let retry_req = build_req(&fresh_sid)?;
                self.execute_http(&retry_req).await
            }
            Err(err) => Err(err),
        }
    }

    /// Fail-closed active-element clear for `type_text(..., clear = true)`.
    ///
    /// Never silently falls through to `/wda/keys` if `/element/active` or `/clear` fails.
    /// If WDA rejects the session with `404 invalid session id` between `/element/active`
    /// and `/element/{id}/clear`, recreates the session once and re-fetches `/element/active`
    /// under the fresh session rather than reusing a stale session's element ID.
    async fn clear_active_element(&self) -> CoreResult<()> {
        let mut retried_stale_session = false;
        loop {
            let (sid, reused_cached) = self.ensure_session_with_origin().await?;
            let active_req = self.get_json(&format!("/session/{sid}/element/active"));
            let active_resp = match self.execute_http(&active_req).await {
                Ok(resp) => resp,
                Err(err)
                    if !retried_stale_session
                        && reused_cached
                        && is_wda_invalid_session_error(&err) =>
                {
                    retried_stale_session = true;
                    debug!(
                        stale_sid = %sid,
                        error = %err,
                        "WDA session expired before /element/active; recreating session once"
                    );
                    let _ = self.recreate_session_if_stale(&sid).await?;
                    continue;
                }
                Err(err) => {
                    return Err(CoreError::with_details(
                        "WDA_CLEAR_FAILED",
                        format!(
                            "WDA clear=true failed while querying /element/active before typing: {err}"
                        ),
                        Some(
                            "Focus an editable input field first or retry without `clear: true`."
                                .to_string(),
                        ),
                        serde_json::json!({
                            "stage": "active_element",
                            "outcome": "not_sent",
                            "cause_code": err.code(),
                        }),
                    ));
                }
            };

            let Some(element_id) = extract_wda_element_id(&active_resp) else {
                return Err(CoreError::with_details(
                    "WDA_CLEAR_FAILED",
                    "WDA clear=true failed: /element/active response did not include a valid element ID",
                    Some(
                        "Focus an editable input field first or retry without `clear: true`."
                            .to_string(),
                    ),
                    serde_json::json!({
                        "stage": "active_element",
                        "outcome": "not_sent",
                    }),
                ));
            };

            let clear_req = self.post_json(
                &format!("/session/{sid}/element/{element_id}/clear"),
                serde_json::json!({}),
            );
            match self.execute_http(&clear_req).await {
                Ok(_) => return Ok(()),
                Err(err) if !retried_stale_session && is_wda_invalid_session_error(&err) => {
                    retried_stale_session = true;
                    debug!(
                        stale_sid = %sid,
                        stale_element_id = %element_id,
                        error = %err,
                        "WDA session expired between /element/active and /clear; recreating session and re-fetching active element"
                    );
                    let _ = self.recreate_session_if_stale(&sid).await?;
                    continue;
                }
                Err(err) => {
                    let uncertain_after_dispatch = matches!(
                        err.code(),
                        "WDA_TIMEOUT" | "WDA_CONNECTION_FAILED" | "WDA_PROTOCOL_ERROR"
                    );
                    let details = serde_json::json!({
                        "stage": "element_clear",
                        "element_id": element_id,
                        "cause_code": err.code(),
                    });
                    if uncertain_after_dispatch {
                        return Err(CoreError::unknown_outcome(
                            "WDA_CLEAR_FAILED",
                            format!(
                                "WDA clear=true failed after dispatching /element/{element_id}/clear: {err}"
                            ),
                            None,
                            details,
                        ));
                    }
                    return Err(CoreError::with_details(
                        "WDA_CLEAR_FAILED",
                        format!(
                            "WDA clear=true failed on /element/{element_id}/clear before typing: {err}"
                        ),
                        Some(
                            "Inspect the field state with observe/read before retrying."
                                .to_string(),
                        ),
                        details,
                    ));
                }
            }
        }
    }

    fn get_json(&self, path: &str) -> WdaHttpRequest {
        self.get_json_with_timeout(path, self.config.request_timeout)
    }

    fn get_json_with_timeout(&self, path: &str, timeout: Duration) -> WdaHttpRequest {
        let mut headers = BTreeMap::new();
        headers.insert("Accept".into(), "application/json".into());
        WdaHttpRequest {
            method: WdaHttpMethod::Get,
            url: self.config.endpoint_url(path),
            headers,
            body: None,
            timeout,
        }
    }

    fn post_json(&self, path: &str, body: Value) -> WdaHttpRequest {
        let mut headers = BTreeMap::new();
        headers.insert("Accept".into(), "application/json".into());
        headers.insert("Content-Type".into(), "application/json".into());
        WdaHttpRequest {
            method: WdaHttpMethod::Post,
            url: self.config.endpoint_url(path),
            headers,
            body: Some(body),
            timeout: self.config.request_timeout,
        }
    }

    async fn hid_to_points(&self, hx: u16, hy: u16) -> (f64, f64) {
        let (pw, ph) = *self.point_size.lock().await;
        let x = (f64::from(hx) / 65535.0) * pw.max(1.0);
        let y = (f64::from(hy) / 65535.0) * ph.max(1.0);
        (x, y)
    }
}

/// Strictly detect WDA pre-dispatch stale-session rejections:
/// - HTTP 404 with W3C `value.error == "invalid session id"` (case-insensitive), OR
/// - Legacy WDA HTTP 404 with NO `value.error` field and exact `value.message == "Session does not exist"`.
///
/// Never matches HTTP 500, transport/timeout errors, arbitrary substrings, or HTTP 404
/// `unknown command` / `no such element` / `stale element reference`.
fn is_wda_invalid_session_error(err: &CoreError) -> bool {
    let CoreError::Coded { code, details, .. } = err else {
        return false;
    };
    if code != "WDA_HTTP_ERROR" {
        return false;
    }
    if details.get("http_status").and_then(Value::as_u64) != Some(404) {
        return false;
    }
    let wda_error = details
        .get("wda_error")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    if let Some(err_code) = wda_error {
        return err_code.eq_ignore_ascii_case("invalid session id");
    }
    details
        .get("wda_message")
        .and_then(Value::as_str)
        .map(str::trim)
        == Some("Session does not exist")
}

fn extract_wda_element_id(resp: &Value) -> Option<String> {
    let val = resp.get("value")?;
    val.get("element-6066-11e4-a52e-4f735466cecf")
        .or_else(|| val.get("ELEMENT"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|id| !id.is_empty() && !id.contains('/') && !id.contains('?') && !id.contains('#'))
        .map(ToString::to_string)
}

fn decode_http_chunked_body(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < raw.len() {
        let Some(rel_end) = raw[pos..].windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let size_str = String::from_utf8_lossy(&raw[pos..pos + rel_end]);
        let hex_part = size_str.split(';').next().unwrap_or("").trim();
        let Ok(chunk_len) = usize::from_str_radix(hex_part, 16) else {
            break;
        };
        pos += rel_end + 2;
        if chunk_len == 0 || pos + chunk_len > raw.len() {
            break;
        }
        out.extend_from_slice(&raw[pos..pos + chunk_len]);
        pos += chunk_len;
        if raw.get(pos..pos + 2) == Some(b"\r\n") {
            pos += 2;
        }
    }
    out
}

fn is_valid_wda_ax_node(node: &Value) -> bool {
    let Some(map) = node.as_object() else {
        return false;
    };
    if map.is_empty() {
        return false;
    }
    ["type", "rect", "children", "label", "name", "bundleId"]
        .iter()
        .any(|key| map.contains_key(*key))
}

fn parse_wda_json_tree_into_ax(root: &Value) -> AxScreen {
    fn map_wda_role(raw_type: &str) -> String {
        let low = raw_type.trim().to_ascii_lowercase();
        let stripped = low.strip_prefix("xcuielementtype").unwrap_or(&low);
        match stripped {
            "application" => "application",
            "window" => "window",
            "button" => "button",
            "statictext" => "text",
            "textfield" => "text_field",
            "securetextfield" => "secure_text_field",
            "searchfield" => "search_field",
            "switch" | "toggle" => "switch",
            "slider" => "slider",
            "tabbar" => "tab_bar",
            "key" => "key",
            "image" => "image",
            "link" => "link",
            other if !other.is_empty() => other,
            _ => "other",
        }
        .to_string()
    }

    #[derive(Default)]
    struct ViewportTracker {
        root_app_dims: Option<(f64, f64)>,
        window_dims: Option<(f64, f64)>,
        visible_fallback_dims: (f64, f64),
    }

    impl ViewportTracker {
        fn observe(&mut self, role: &str, depth: usize, visible: bool, frame: AxRect) {
            if !(frame.w.is_finite()
                && frame.h.is_finite()
                && frame.x.is_finite()
                && frame.y.is_finite())
                || frame.w <= 0.0
                || frame.h <= 0.0
            {
                return;
            }
            if depth == 0 && (role == "application" || role == "window") {
                self.root_app_dims = Some((frame.w, frame.h));
                return;
            }
            if role == "window" && depth <= 2 && visible {
                self.window_dims = Some(match self.window_dims {
                    Some((w, h)) => (w.max(frame.w), h.max(frame.h)),
                    None => (frame.w, frame.h),
                });
                return;
            }
            if visible {
                self.visible_fallback_dims.0 = self.visible_fallback_dims.0.max(frame.x + frame.w);
                self.visible_fallback_dims.1 = self.visible_fallback_dims.1.max(frame.y + frame.h);
            }
        }

        fn resolved_viewport(&self) -> (f64, f64) {
            self.root_app_dims
                .or(self.window_dims)
                .unwrap_or(self.visible_fallback_dims)
        }
    }

    fn walk(
        node: &Value,
        parent: Option<&str>,
        depth: usize,
        next_idx: &mut usize,
        apps: &mut Vec<AxAppInfo>,
        elements: &mut Vec<AxElement>,
        viewport: &mut ViewportTracker,
    ) {
        if !is_valid_wda_ax_node(node) {
            return;
        }
        let id = format!("wda{:05}", *next_idx);
        *next_idx += 1;
        let raw_type = node.get("type").and_then(Value::as_str).unwrap_or("Other");
        let role = map_wda_role(raw_type);
        let label = node
            .get("label")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        let identifier = node
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        let value = node.get("value").and_then(|v| match v {
            Value::String(s) if !s.is_empty() => Some(s.clone()),
            Value::Number(n) => Some(n.to_string()),
            Value::Bool(b) => Some(b.to_string()),
            _ => None,
        });
        let enabled = node
            .get("isEnabled")
            .and_then(|v| v.as_bool().or_else(|| v.as_str().map(|s| s == "1")))
            .unwrap_or(true);
        let visible = node
            .get("isVisible")
            .and_then(|v| v.as_bool().or_else(|| v.as_str().map(|s| s == "1")))
            .unwrap_or(true);
        let focused = node
            .get("isFocused")
            .and_then(|v| v.as_bool().or_else(|| v.as_str().map(|s| s == "1")))
            .unwrap_or(false);
        let frame = node.get("rect").and_then(|r| {
            let x = r.get("x")?.as_f64()?;
            let y = r.get("y")?.as_f64()?;
            let w = r.get("width")?.as_f64()?;
            let h = r.get("height")?.as_f64()?;
            let rect = AxRect { x, y, w, h };
            viewport.observe(&role, depth, visible, rect);
            Some(rect)
        });

        if role == "application" {
            apps.push(AxAppInfo {
                name: label.clone().or_else(|| identifier.clone()),
                pid: 1,
                bundle_id: node
                    .get("bundleId")
                    .and_then(Value::as_str)
                    .map(ToString::to_string),
            });
        }

        elements.push(AxElement {
            id: id.clone(),
            role,
            label,
            value,
            identifier,
            hint: None,
            frame,
            traits: Vec::new(),
            enabled,
            selected: false,
            focused,
            parent: parent.map(ToString::to_string),
            depth,
            pid: 1,
            app_pid: None,
            on_screen: visible,
            raw: None,
            key: None,
        });

        if let Some(children) = node.get("children").and_then(Value::as_array) {
            for child in children {
                walk(
                    child,
                    Some(&id),
                    depth + 1,
                    next_idx,
                    apps,
                    elements,
                    viewport,
                );
            }
        }
    }

    let tree_root = root.get("value").unwrap_or(root);
    if !is_valid_wda_ax_node(tree_root) {
        return AxScreen {
            width: 0.0,
            height: 0.0,
            apps: Vec::new(),
            elements: Vec::new(),
            element_count: 0,
        };
    }
    let mut apps = Vec::new();
    let mut elements = Vec::new();
    let mut next_idx = 1usize;
    let mut viewport = ViewportTracker::default();
    walk(
        tree_root,
        None,
        0,
        &mut next_idx,
        &mut apps,
        &mut elements,
        &mut viewport,
    );
    let (width, height) = viewport.resolved_viewport();
    let element_count = elements.len();
    AxScreen {
        width,
        height,
        apps,
        elements,
        element_count,
    }
}

#[async_trait]
impl PhoneBackend for WdaHttpBackend {
    fn platform(&self) -> &'static str {
        "ios"
    }

    async fn list_devices(&self) -> CoreResult<Vec<DiscoveredDevice>> {
        let info = self.status().await?;
        Ok(vec![DiscoveredDevice {
            udid: info.udid,
            connection_type: "WDA HTTP".to_string(),
            transport: TransportKind::Wifi,
            name: info.device_name,
            product_type: info.product_type,
            ios_version: info.ios_version,
            address: Some(self.config.base_url.clone()),
            port: None,
            paired: true,
        }])
    }

    async fn status(&self) -> CoreResult<PhysicalDeviceInfo> {
        let req = build_wda_status_request(&self.config);
        let resp = self.execute_http(&req).await?;
        let val = resp.get("value").unwrap_or(&resp);
        let ios_version = val
            .get("os")
            .and_then(|o| o.get("version"))
            .and_then(Value::as_str)
            .map(ToString::to_string);
        let udid = val
            .get("udid")
            .or_else(|| val.get("ios").and_then(|i| i.get("udid")))
            .and_then(Value::as_str)
            .unwrap_or("wda-device")
            .to_string();
        let device_name = val
            .get("os")
            .and_then(|o| o.get("name"))
            .and_then(Value::as_str)
            .map(ToString::to_string);
        let (pw, ph) = *self.point_size.lock().await;
        let locked_req = self.get_json_with_timeout("/wda/locked", self.config.connect_timeout);
        let (locked, lock_state_source) = match self
            .execute_http(&locked_req)
            .await
            .ok()
            .and_then(|r| r.get("value").and_then(Value::as_bool))
        {
            Some(is_locked) => (Some(is_locked), Some("wda_locked".to_string())),
            None => (None, Some("unavailable".to_string())),
        };
        Ok(PhysicalDeviceInfo {
            connected: true,
            udid,
            device_name,
            product_type: Some("WDA-iOS".into()),
            device_class: DeviceClass::IPhone,
            ios_version,
            build_version: None,
            transport: TransportKind::Wifi,
            screen_width: Some((pw * 3.0).round() as u32),
            screen_height: Some((ph * 3.0).round() as u32),
            point_width: Some(pw.round() as u32),
            point_height: Some(ph.round() as u32),
            scale: Some(3.0),
            orientation: Orientation::Portrait,
            locked,
            lock_state_source,
            warnings: Vec::new(),
            developer_mode_enabled: Some(true),
            ddi_mounted: Some(true),
            rsd_services: vec!["wda.http".into()],
        })
    }

    async fn screenshot(&self, jpeg: bool) -> CoreResult<Vec<u8>> {
        let sid = self.session_id.lock().await.clone();
        let req = build_wda_screenshot_request(&self.config, sid.as_deref())?;
        let resp = match self.execute_http(&req).await {
            Ok(resp) => resp,
            Err(err) if sid.is_some() && is_wda_invalid_session_error(&err) => {
                let stale = sid.as_deref().unwrap_or_default();
                let fresh_sid = self.recreate_session_if_stale(stale).await?;
                let retry_req = build_wda_screenshot_request(&self.config, Some(&fresh_sid))?;
                self.execute_http(&retry_req).await?
            }
            Err(err) => return Err(err),
        };
        let b64 = resp.get("value").and_then(Value::as_str).ok_or_else(|| {
            CoreError::coded("WDA_PROTOCOL_ERROR", "WDA /screenshot missing base64 value")
        })?;
        let cleaned: String = b64.chars().filter(|c| !c.is_ascii_whitespace()).collect();
        let png_bytes = base64::engine::general_purpose::STANDARD
            .decode(cleaned)
            .map_err(|e| {
                CoreError::coded(
                    "WDA_PROTOCOL_ERROR",
                    format!("Invalid base64 screenshot: {e}"),
                )
            })?;
        if let Ok(img) = image::load_from_memory(&png_bytes) {
            let pw = (f64::from(img.width()) / 3.0).max(320.0);
            let ph = (f64::from(img.height()) / 3.0).max(480.0);
            *self.point_size.lock().await = (pw, ph);
            if jpeg {
                let mut cur = Cursor::new(Vec::new());
                img.write_to(&mut cur, ImageFormat::Jpeg)
                    .map_err(|e| CoreError::Vision(e.into()))?;
                return Ok(cur.into_inner());
            }
        }
        Ok(png_bytes)
    }

    async fn list_apps(
        &self,
        _include_hidden: bool,
        _include_internal: bool,
        _query: Option<&str>,
    ) -> CoreResult<Vec<AppInfoEntry>> {
        Ok(Vec::new())
    }

    async fn launch_app(
        &self,
        bundle_id: &str,
        arguments: &[String],
        _kill_existing: bool,
        environment: Option<&HashMap<String, String>>,
    ) -> CoreResult<u32> {
        let payload = serde_json::json!({
            "bundleId": bundle_id,
            "arguments": arguments,
            "environment": environment.cloned().unwrap_or_default(),
        });
        let _ = self
            .execute_session_http(|sid| {
                Ok(self.post_json(&format!("/session/{sid}/wda/apps/launch"), payload.clone()))
            })
            .await?;
        Ok(1)
    }

    async fn terminate_app(&self, bundle_id: &str) -> CoreResult<Vec<u32>> {
        let payload = serde_json::json!({ "bundleId": bundle_id });
        let _ = self
            .execute_session_http(|sid| {
                Ok(self.post_json(
                    &format!("/session/{sid}/wda/apps/terminate"),
                    payload.clone(),
                ))
            })
            .await?;
        Ok(vec![1])
    }

    async fn icons(&self) -> CoreResult<Vec<IconEntry>> {
        Ok(Vec::new())
    }

    async fn rotate(&self, direction: &str) -> CoreResult<String> {
        let orient = match direction.trim().to_ascii_lowercase().as_str() {
            "portrait" => "PORTRAIT",
            "left" | "right" | "landscape" | "landscape_left" | "landscape_right" => "LANDSCAPE",
            _ => {
                return Err(CoreError::coded(
                    "INVALID_PARAMS",
                    format!(
                        "Unsupported WDA rotation orientation {direction:?}; expected 'portrait', 'landscape', 'left', or 'right'."
                    ),
                ));
            }
        };
        let payload = serde_json::json!({ "orientation": orient });
        let _ = self
            .execute_session_http(|sid| {
                Ok(self.post_json(&format!("/session/{sid}/orientation"), payload.clone()))
            })
            .await?;
        Ok(orient.to_string())
    }

    async fn tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
        let (x, y) = self.hid_to_points(hx, hy).await;
        let _ = self
            .execute_session_http(|sid| Ok(build_wda_tap_request(&self.config, sid, x, y)?))
            .await?;
        Ok(())
    }

    async fn double_tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
        let (x, y) = self.hid_to_points(hx, hy).await;
        let payload = serde_json::json!({ "x": x, "y": y });
        let _ = self
            .execute_session_http(|sid| {
                Ok(self.post_json(&format!("/session/{sid}/wda/doubleTap"), payload.clone()))
            })
            .await?;
        Ok(())
    }

    async fn long_press(&self, hx: u16, hy: u16, hold_secs: f64) -> CoreResult<()> {
        let (x, y) = self.hid_to_points(hx, hy).await;
        let payload = serde_json::json!({ "x": x, "y": y, "duration": hold_secs.clamp(0.1, 15.0) });
        let _ = self
            .execute_session_http(|sid| {
                Ok(self.post_json(&format!("/session/{sid}/wda/touchAndHold"), payload.clone()))
            })
            .await?;
        Ok(())
    }

    async fn drag(
        &self,
        x1: u16,
        y1: u16,
        x2: u16,
        y2: u16,
        duration_secs: f64,
        _steps: usize,
    ) -> CoreResult<()> {
        let (fx, fy) = self.hid_to_points(x1, y1).await;
        let (tx, ty) = self.hid_to_points(x2, y2).await;
        let payload = serde_json::json!({
            "fromX": fx,
            "fromY": fy,
            "toX": tx,
            "toY": ty,
            "duration": duration_secs.clamp(0.05, 10.0),
        });
        let _ = self
            .execute_session_http(|sid| {
                Ok(self.post_json(
                    &format!("/session/{sid}/wda/dragfromtoforduration"),
                    payload.clone(),
                ))
            })
            .await?;
        Ok(())
    }

    async fn pinch(
        &self,
        _cx: u16,
        _cy: u16,
        _scale: f64,
        _rotate_deg: f64,
        _duration_secs: f64,
        _steps: usize,
    ) -> CoreResult<()> {
        Err(CoreError::coded(
            "UNSUPPORTED",
            "Two-finger HID pinch requires native CoreDevice (iOS 27+) or an element-scoped WDA pinch.",
        ))
    }

    async fn type_text(
        &self,
        text: &str,
        _type_method: &str,
        clear: bool,
        submit: bool,
    ) -> CoreResult<String> {
        if clear {
            self.clear_active_element().await?;
        }
        let mut chars: Vec<String> = text.chars().map(|c| c.to_string()).collect();
        if submit {
            chars.push("\n".to_string());
        }
        let payload = serde_json::json!({ "value": chars });
        let _ = self
            .execute_session_http(|sid| {
                Ok(self.post_json(&format!("/session/{sid}/wda/keys"), payload.clone()))
            })
            .await?;
        Ok("wda_keys".to_string())
    }

    async fn press_key(&self, key_spec: &str, count: usize) -> CoreResult<()> {
        let lowered = key_spec.trim().to_ascii_lowercase();
        let ch = match lowered.as_str() {
            "enter" | "return" => "\n",
            "backspace" | "delete" => "\u{8}",
            "tab" => "\t",
            other => other,
        };
        for _ in 0..count.max(1) {
            let _ = self.type_text(ch, "wda", false, false).await?;
        }
        Ok(())
    }

    async fn press_button(&self, button: HardwareButton, _hold_ms: u64) -> CoreResult<()> {
        match button {
            HardwareButton::Home => {
                let req = self.post_json("/wda/homescreen", serde_json::json!({}));
                let _ = self.execute_http(&req).await?;
            }
            HardwareButton::Lock => {
                let req = self.post_json("/wda/lock", serde_json::json!({}));
                let _ = self.execute_http(&req).await?;
            }
            HardwareButton::VolumeUp | HardwareButton::VolumeDown => {
                let name = if matches!(button, HardwareButton::VolumeUp) {
                    "volumeUp"
                } else {
                    "volumeDown"
                };
                let payload = serde_json::json!({ "name": name });
                let _ = self
                    .execute_session_http(|sid| {
                        Ok(self
                            .post_json(&format!("/session/{sid}/wda/pressButton"), payload.clone()))
                    })
                    .await?;
            }
            other => {
                return Err(CoreError::coded(
                    "UNSUPPORTED",
                    format!("Hardware button {other:?} is not supported over WDA HTTP fallback"),
                ));
            }
        }
        Ok(())
    }

    async fn keep_awake_pulse(&self) -> CoreResult<()> {
        Ok(())
    }

    async fn sleep_hid_and_display(&self) -> CoreResult<()> {
        if let Some(sid) = self.session_id.lock().await.take()
            && let Ok(req) = build_wda_delete_session_request(&self.config, &sid)
        {
            let _ = self.execute_http(&req).await;
        }
        Ok(())
    }

    async fn display_status(&self) -> CoreResult<Value> {
        Ok(serde_json::json!({ "active": true, "transport": "wda_http" }))
    }

    async fn read_ax(
        &self,
        _max_age: Option<Duration>,
        _full: bool,
        _include_offscreen: bool,
        _raw: bool,
    ) -> CoreResult<(u64, AxScreen)> {
        let sid = self.session_id.lock().await.clone();
        let req = build_wda_source_request(&self.config, sid.as_deref(), WdaSourceFormat::Json)?;
        let resp = match self.execute_http(&req).await {
            Ok(resp) => resp,
            Err(err) if sid.is_some() && is_wda_invalid_session_error(&err) => {
                let stale = sid.as_deref().unwrap_or_default();
                let fresh_sid = self.recreate_session_if_stale(stale).await?;
                let retry_req = build_wda_source_request(
                    &self.config,
                    Some(&fresh_sid),
                    WdaSourceFormat::Json,
                )?;
                self.execute_http(&retry_req).await?
            }
            Err(err) => return Err(err),
        };
        let screen = parse_wda_json_tree_into_ax(&resp);
        if screen.elements.is_empty() {
            return Err(CoreError::coded(
                "WDA_EMPTY_AX_TREE",
                "WDA /source returned an empty response with no accessibility elements.",
            ));
        }
        if screen.width > 0.0 && screen.height > 0.0 {
            *self.point_size.lock().await = (screen.width, screen.height);
        }
        let seq = self.ax_seq.fetch_add(1, Ordering::Relaxed) + 1;
        Ok((seq, screen))
    }

    async fn push_file(
        &self,
        _local_path: &Path,
        _remote_path: &str,
        _domain: FileDomain,
        _identifier: Option<&str>,
        _transport: FileTransport,
    ) -> CoreResult<u64> {
        Err(CoreError::coded(
            "UNSUPPORTED",
            "File push requires CoreDevice or USB AFC.",
        ))
    }

    async fn pull_file(
        &self,
        _remote_path: &str,
        _local_path: &Path,
        _overwrite: bool,
        _domain: FileDomain,
        _identifier: Option<&str>,
        _transport: FileTransport,
    ) -> CoreResult<u64> {
        Err(CoreError::coded(
            "UNSUPPORTED",
            "File pull requires CoreDevice or USB AFC.",
        ))
    }

    async fn syslog_start(&self, _pid: Option<u32>) -> CoreResult<SyslogStatus> {
        Err(CoreError::coded(
            "UNSUPPORTED",
            "Syslog streaming requires USB OsTraceRelay or CoreDevice RSD.",
        ))
    }

    async fn syslog_read(&self, _filter: &SyslogFilter) -> CoreResult<Vec<SyslogEntry>> {
        Ok(Vec::new())
    }

    async fn syslog_stop(&self) -> CoreResult<SyslogStatus> {
        Err(CoreError::coded(
            "UNSUPPORTED",
            "Syslog streaming requires USB OsTraceRelay or CoreDevice RSD.",
        ))
    }

    async fn syslog_status(&self) -> CoreResult<SyslogStatus> {
        Ok(SyslogStatus {
            running: false,
            buffered_entries: 0,
            buffered_bytes: 0,
            max_entries: 0,
            max_bytes: 0,
            latest_seq: 0,
            dropped_entries: 0,
        })
    }

    async fn record_start(
        &self,
        _output_path: std::path::PathBuf,
        _display_id: i64,
        _rotation: u16,
        _max_seconds: Option<f64>,
    ) -> CoreResult<RecordingStatus> {
        Err(CoreError::coded(
            "UNSUPPORTED",
            "Native HEVC MP4 recording requires CoreDevice DisplayService.",
        ))
    }

    async fn record_stop(&self) -> CoreResult<RecordingStatus> {
        Err(CoreError::coded(
            "UNSUPPORTED",
            "Native HEVC MP4 recording requires CoreDevice DisplayService.",
        ))
    }

    async fn record_status(&self) -> CoreResult<RecordingStatus> {
        Ok(RecordingStatus {
            recording: false,
            output_path: None,
            frames: 0,
            keyframes: 0,
            rtp_packets: 0,
            bytes_written: 0,
            width: None,
            height: None,
            error: None,
        })
    }

    async fn open_url(&self, url: &str, bundle_id: Option<&str>) -> CoreResult<(String, u32)> {
        validate_url(url)?;
        let payload = serde_json::json!({ "url": url });
        let _ = self
            .execute_session_http(|sid| {
                Ok(self.post_json(&format!("/session/{sid}/url"), payload.clone()))
            })
            .await?;
        Ok((
            bundle_id
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("com.apple.mobilesafari")
                .to_string(),
            0,
        ))
    }
}

#[cfg(test)]
mod session_guard_tests {
    use super::*;
    use agent_iphone_protocol::{ProtocolError, ProtocolResult};

    struct FakeSession {
        id: u64,
    }

    impl FakeSession {
        async fn hang_list_apps(&mut self) -> ProtocolResult<Vec<String>> {
            std::future::pending::<()>().await;
            unreachable!()
        }

        async fn status(&mut self) -> ProtocolResult<u64> {
            Ok(self.id)
        }
    }

    #[tokio::test]
    async fn guarded_session_recovers_from_hung_list_apps_timeout_and_allows_subsequent_status() {
        let session: Mutex<Option<FakeSession>> = Mutex::new(None);
        let generation = AtomicU64::new(0);
        let next_id = AtomicU64::new(1);

        let connect = || {
            let id = next_id.fetch_add(1, Ordering::SeqCst);
            async move { Ok::<FakeSession, ProtocolError>(FakeSession { id }) }
        };

        // Call 1: hung list_apps times out quickly, drops the tainted session, and releases mutex.
        let err = guarded_session_call!(
            &session,
            &generation,
            "list_apps",
            Duration::from_millis(200),
            Duration::from_millis(80),
            connect(),
            |s| s.hang_list_apps()
        )
        .unwrap_err();
        assert_eq!(err.code(), "TIMEOUT");
        assert_eq!(generation.load(Ordering::SeqCst), 1);
        assert!(
            session.lock().await.is_none(),
            "timed-out session must be evicted so next call reconnects cleanly"
        );

        // Call 2: subsequent status immediately reconnects (generation == 2) and succeeds.
        let sid = guarded_session_call!(
            &session,
            &generation,
            "status",
            Duration::from_millis(200),
            Duration::from_millis(200),
            connect(),
            |s| s.status()
        )
        .unwrap();
        assert_eq!(sid, 2);
        assert_eq!(generation.load(Ordering::SeqCst), 2);
        assert!(session.lock().await.is_some());
    }

    #[tokio::test]
    async fn guarded_session_evicts_tainted_session_on_mid_flight_cancellation() {
        let session = Arc::new(Mutex::new(None::<FakeSession>));
        let generation = Arc::new(AtomicU64::new(0));
        let next_id = Arc::new(AtomicU64::new(1));
        let started = Arc::new(tokio::sync::Notify::new());

        let sess_bg = Arc::clone(&session);
        let gen_bg = Arc::clone(&generation);
        let id_bg = Arc::clone(&next_id);
        let started_bg = Arc::clone(&started);

        let task = tokio::spawn(async move {
            let connect = || {
                let id = id_bg.fetch_add(1, Ordering::SeqCst);
                async move { Ok::<FakeSession, ProtocolError>(FakeSession { id }) }
            };
            let _ = guarded_session_call!(
                &sess_bg,
                &gen_bg,
                "list_apps",
                Duration::from_secs(1),
                Duration::from_secs(30),
                connect(),
                |s| async {
                    started_bg.notify_one();
                    s.hang_list_apps().await
                }
            );
        });

        // Wait until task holds the session mutex inside `hang_list_apps`, then abort it.
        started.notified().await;
        tokio::time::sleep(Duration::from_millis(15)).await;
        task.abort();
        let _ = task.await;

        assert!(
            session.lock().await.is_none(),
            "aborted in-flight RPC must evict the session and unlock the mutex"
        );

        let id_next = next_id.fetch_add(1, Ordering::SeqCst);
        let sid = guarded_session_call!(
            &session,
            &generation,
            "status",
            Duration::from_secs(1),
            Duration::from_secs(1),
            async move { Ok::<FakeSession, ProtocolError>(FakeSession { id: id_next }) },
            |s| s.status()
        )
        .unwrap();
        assert_eq!(sid, 2);
        assert_eq!(generation.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn phone_client_heavy_futures_stay_small() {
        use crate::service::{
            ObserveOptions, PhoneAction, PhoneClient, WaitAuthOptions, WaitOptions,
            WaitReadyOptions,
        };

        const MAX_FUT_BYTES: usize = 16 * 1024;
        let client = PhoneClient::ios(ConnectionConfig::default(), false, false);
        let obs_opts = ObserveOptions::default();
        let act = PhoneAction::default();
        let wait_opts = WaitOptions::default();
        let wait_auth_opts = WaitAuthOptions::default();
        let wait_ready_opts = WaitReadyOptions::default();

        let checks: [(&str, usize); 10] = [
            ("status", std::mem::size_of_val(&client.status())),
            ("observe", std::mem::size_of_val(&client.observe(&obs_opts))),
            ("act", std::mem::size_of_val(&client.act(&act))),
            (
                "batch",
                std::mem::size_of_val(&client.batch(
                    &[],
                    None,
                    true,
                    false,
                    None,
                    false,
                    false,
                    false,
                    None,
                )),
            ),
            ("wait", std::mem::size_of_val(&client.wait(&wait_opts))),
            (
                "wait_auth",
                std::mem::size_of_val(&client.wait_auth(&wait_auth_opts)),
            ),
            (
                "wait_ready",
                std::mem::size_of_val(&client.wait_ready(&wait_ready_opts)),
            ),
            ("doctor", std::mem::size_of_val(&client.doctor(false, true))),
            ("diagnose", std::mem::size_of_val(&client.diagnose(None))),
            (
                "connect",
                std::mem::size_of_val(&client.connect("connect", Some("127.0.0.1"), None, None)),
            ),
        ];

        for (name, size) in checks {
            assert!(
                size <= MAX_FUT_BYTES,
                "PhoneClient::{name} future too large: {size} bytes (max {MAX_FUT_BYTES})"
            );
        }
    }

    #[tokio::test]
    async fn wda_rotate_rejects_unknown_and_upside_down_orientations() {
        let wda = WdaHttpBackend::from_url("http://127.0.0.1:1").unwrap();
        for bad in ["upside_down", "portrait_upside_down", "diagonal", "180", ""] {
            let err = PhoneBackend::rotate(&wda, bad)
                .await
                .expect_err(&format!("invalid WDA rotation {bad:?} must fail"));
            assert_eq!(err.code(), "INVALID_PARAMS");
        }
    }

    #[test]
    fn app_launch_failed_does_not_reset_active_protocol_session() {
        let err = agent_iphone_protocol::ProtocolError::AppLaunchFailed {
            bundle_id: "kr.co.ypbooks.mapp".into(),
            code: Some(10004),
            message: "PID could not be determined".into(),
        };
        assert!(!should_reset_session_on_protocol_error(&err));
        assert!(should_reset_session_on_protocol_error(
            &agent_iphone_protocol::ProtocolError::Timeout("timed out".into())
        ));
    }

    #[test]
    fn append_configured_wifi_device_exposes_tailscale_target_without_duplication() {
        let backend = IosCoreDeviceBackend::new(ConnectionConfig {
            udid: Some("00008101-000478C60EF8001E".to_string()),
            wifi_host: Some("100.75.223.56".to_string()),
            wifi_port: Some(59761),
            ..Default::default()
        });
        *backend.last_device_info.write().unwrap() = Some(PhysicalDeviceInfo {
            connected: true,
            udid: "00008101-000478C60EF8001E".to_string(),
            device_name: Some("iPad Air".to_string()),
            product_type: Some("iPad13,1".to_string()),
            device_class: agent_iphone_protocol::DeviceClass::IPad,
            ios_version: Some("27.2.1".to_string()),
            build_version: None,
            transport: TransportKind::Wifi,
            screen_width: Some(1640),
            screen_height: Some(2360),
            point_width: Some(820),
            point_height: Some(1180),
            scale: Some(2.0),
            orientation: agent_iphone_protocol::Orientation::LandscapeLeft,
            locked: None,
            lock_state_source: None,
            warnings: Vec::new(),
            developer_mode_enabled: Some(true),
            ddi_mounted: Some(true),
            rsd_services: Vec::new(),
        });

        let mut devices = vec![DiscoveredDevice {
            udid: "00008140-000E49383A30801C".to_string(),
            connection_type: "USB".to_string(),
            transport: TransportKind::Usb,
            name: None,
            product_type: Some("iPhone17,3".to_string()),
            ios_version: Some("27.2.1".to_string()),
            address: None,
            port: None,
            paired: true,
        }];
        backend.append_configured_wifi_device(&mut devices);
        assert_eq!(devices.len(), 2);
        let wifi = &devices[1];
        assert_eq!(wifi.udid, "00008101-000478C60EF8001E");
        assert_eq!(wifi.transport, TransportKind::Wifi);
        assert_eq!(wifi.connection_type, "Tailscale");
        assert_eq!(wifi.address.as_deref(), Some("100.75.223.56"));
        assert_eq!(wifi.port, Some(59761));
        assert_eq!(wifi.product_type.as_deref(), Some("iPad13,1"));
        assert_eq!(wifi.ios_version.as_deref(), Some("27.2.1"));

        // Second call must not duplicate the entry.
        backend.append_configured_wifi_device(&mut devices);
        assert_eq!(devices.len(), 2);
    }

    async fn spawn_mock_wda_server<F>(
        handler: F,
    ) -> (
        String,
        Arc<Mutex<Vec<(String, String, String)>>>,
        tokio::task::JoinHandle<()>,
    )
    where
        F: Fn(&str, &str, &str) -> (u16, String) + Send + Sync + 'static,
    {
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let recorded_bg = Arc::clone(&recorded);
        let handler = Arc::new(handler);

        let handle = tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let recorded_req = Arc::clone(&recorded_bg);
                let handler_req = Arc::clone(&handler);
                tokio::spawn(async move {
                    let mut raw = Vec::new();
                    let mut tmp = [0u8; 4096];
                    let hdr_end = loop {
                        let Ok(n) = stream.read(&mut tmp).await else {
                            return;
                        };
                        if n == 0 {
                            return;
                        }
                        raw.extend_from_slice(&tmp[..n]);
                        if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                            break pos;
                        }
                    };
                    let hdr_str = String::from_utf8_lossy(&raw[..hdr_end]).to_string();
                    let mut lines = hdr_str.lines();
                    let req_line = lines.next().unwrap_or_default();
                    let mut req_parts = req_line.split_whitespace();
                    let method = req_parts.next().unwrap_or_default().to_string();
                    let path = req_parts.next().unwrap_or_default().to_string();
                    let content_len = lines
                        .find_map(|l| {
                            let (k, v) = l.split_once(':')?;
                            if k.eq_ignore_ascii_case("content-length") {
                                v.trim().parse::<usize>().ok()
                            } else {
                                None
                            }
                        })
                        .unwrap_or(0);
                    let mut body_bytes = raw[hdr_end + 4..].to_vec();
                    while body_bytes.len() < content_len {
                        let Ok(n) = stream.read(&mut tmp).await else {
                            break;
                        };
                        if n == 0 {
                            break;
                        }
                        body_bytes.extend_from_slice(&tmp[..n]);
                    }
                    body_bytes.truncate(content_len);
                    let body_str = String::from_utf8_lossy(&body_bytes).to_string();
                    recorded_req.lock().await.push((
                        method.clone(),
                        path.clone(),
                        body_str.clone(),
                    ));
                    let (status, resp_body) = handler_req(&method, &path, &body_str);
                    let reason = match status {
                        200 => "OK",
                        404 => "Not Found",
                        _ => "Error",
                    };
                    let wire = format!(
                        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                        resp_body.len()
                    );
                    let _ = stream.write_all(wire.as_bytes()).await;
                    let _ = stream.flush().await;
                });
            }
        });

        (format!("http://{addr}"), recorded, handle)
    }

    #[tokio::test]
    async fn wda_status_queries_locked_endpoint_and_reports_unavailable_on_404() {
        let mode = Arc::new(AtomicU64::new(0)); // 0=locked true, 1=locked false, 2=404
        let mode_bg = Arc::clone(&mode);
        let (url, _calls, handle) = spawn_mock_wda_server(move |method, path, _body| {
            if method == "GET" && path == "/status" {
                return (
                    200,
                    serde_json::json!({
                        "value": {
                            "os": { "name": "iOS", "version": "27.2.1" },
                            "udid": "wda-mock-udid"
                        }
                    })
                    .to_string(),
                );
            }
            if method == "GET" && path == "/wda/locked" {
                return match mode_bg.load(Ordering::SeqCst) {
                    0 => (200, serde_json::json!({ "value": true }).to_string()),
                    1 => (200, serde_json::json!({ "value": false }).to_string()),
                    _ => (
                        404,
                        serde_json::json!({
                            "value": { "error": "unknown command", "message": "not found" }
                        })
                        .to_string(),
                    ),
                };
            }
            (404, "{}".to_string())
        })
        .await;

        let wda = WdaHttpBackend::from_url(&url).unwrap();

        let s_locked = PhoneBackend::status(&wda).await.unwrap();
        assert_eq!(s_locked.locked, Some(true));
        assert_eq!(s_locked.lock_state_source.as_deref(), Some("wda_locked"));

        mode.store(1, Ordering::SeqCst);
        let s_unlocked = PhoneBackend::status(&wda).await.unwrap();
        assert_eq!(s_unlocked.locked, Some(false));
        assert_eq!(s_unlocked.lock_state_source.as_deref(), Some("wda_locked"));

        mode.store(2, Ordering::SeqCst);
        let s_unavail = PhoneBackend::status(&wda).await.unwrap();
        assert_eq!(s_unavail.locked, None);
        assert_eq!(s_unavail.lock_state_source.as_deref(), Some("unavailable"));

        handle.abort();
    }

    #[tokio::test]
    async fn wda_recovers_once_when_cached_session_id_expires_with_404_invalid_session() {
        let session_counter = Arc::new(AtomicU64::new(0));
        let counter_bg = Arc::clone(&session_counter);
        let (url, calls, handle) = spawn_mock_wda_server(move |method, path, _body| {
            if method == "POST" && path == "/session" {
                let n = counter_bg.fetch_add(1, Ordering::SeqCst) + 1;
                return (
                    200,
                    serde_json::json!({ "sessionId": format!("sid-{n}"), "value": {} }).to_string(),
                );
            }
            if method == "POST" && path == "/session/sid-1/wda/tap/0" {
                return (
                    404,
                    serde_json::json!({
                        "value": {
                            "error": "invalid session id",
                            "message": "Session does not exist"
                        }
                    })
                    .to_string(),
                );
            }
            if method == "POST" && path == "/session/sid-2/wda/tap/0" {
                return (200, serde_json::json!({ "value": null }).to_string());
            }
            (404, "{}".to_string())
        })
        .await;

        let wda = WdaHttpBackend::from_url(&url).unwrap();
        // Seed a stale cached session `sid-1`.
        *wda.session_id.lock().await = Some("sid-1".to_string());
        // Advance counter so newly created session is `sid-2`.
        session_counter.store(1, Ordering::SeqCst);

        PhoneBackend::tap(&wda, 32768, 32768).await.unwrap();
        assert_eq!(wda.session_id.lock().await.as_deref(), Some("sid-2"));

        let paths: Vec<String> = calls
            .lock()
            .await
            .iter()
            .map(|(m, p, _)| format!("{m} {p}"))
            .collect();
        assert_eq!(
            paths,
            vec![
                "POST /session/sid-1/wda/tap/0",
                "POST /session",
                "POST /session/sid-2/wda/tap/0",
            ]
        );

        handle.abort();
    }

    #[tokio::test]
    async fn wda_type_text_honors_clear_via_active_element_before_keys() {
        let active_missing = Arc::new(AtomicU64::new(0));
        let active_missing_bg = Arc::clone(&active_missing);
        let (url, calls, handle) = spawn_mock_wda_server(move |method, path, _body| {
            if method == "POST" && path == "/session" {
                return (
                    200,
                    serde_json::json!({ "sessionId": "sid-clear", "value": {} }).to_string(),
                );
            }
            if method == "GET" && path == "/session/sid-clear/element/active" {
                if active_missing_bg.load(Ordering::SeqCst) == 1 {
                    return (
                        404,
                        serde_json::json!({
                            "value": {
                                "error": "no such element",
                                "message": "No active element"
                            }
                        })
                        .to_string(),
                    );
                }
                return (
                    200,
                    serde_json::json!({
                        "value": { "element-6066-11e4-a52e-4f735466cecf": "elem-42" }
                    })
                    .to_string(),
                );
            }
            if method == "POST" && path == "/session/sid-clear/element/elem-42/clear" {
                return (200, serde_json::json!({ "value": null }).to_string());
            }
            if method == "POST" && path == "/session/sid-clear/wda/keys" {
                return (200, serde_json::json!({ "value": null }).to_string());
            }
            (404, "{}".to_string())
        })
        .await;

        let wda = WdaHttpBackend::from_url(&url).unwrap();

        // 1. clear=true queries active element and clears it before posting /wda/keys.
        PhoneBackend::type_text(&wda, "hi", "auto", true, false)
            .await
            .unwrap();
        let reqs_clear: Vec<String> = calls
            .lock()
            .await
            .iter()
            .map(|(m, p, _)| format!("{m} {p}"))
            .collect();
        assert_eq!(
            reqs_clear,
            vec![
                "POST /session",
                "GET /session/sid-clear/element/active",
                "POST /session/sid-clear/element/elem-42/clear",
                "POST /session/sid-clear/wda/keys",
            ]
        );

        // 2. clear=false skips /element/active and /clear and posts /wda/keys directly.
        calls.lock().await.clear();
        PhoneBackend::type_text(&wda, "ok", "auto", false, true)
            .await
            .unwrap();
        let reqs_no_clear: Vec<String> = calls
            .lock()
            .await
            .iter()
            .map(|(m, p, _)| format!("{m} {p}"))
            .collect();
        assert_eq!(reqs_no_clear, vec!["POST /session/sid-clear/wda/keys"]);

        // 3. clear=true fails closed with WDA_CLEAR_FAILED when /element/active returns
        //    404 no such element: /wda/keys must NOT be called and the live session stays cached.
        calls.lock().await.clear();
        active_missing.store(1, Ordering::SeqCst);
        let err = PhoneBackend::type_text(&wda, "fb", "auto", true, false)
            .await
            .expect_err("clear=true must fail closed when no active element exists");
        assert_eq!(err.code(), "WDA_CLEAR_FAILED");
        let reqs_fallback: Vec<String> = calls
            .lock()
            .await
            .iter()
            .map(|(m, p, _)| format!("{m} {p}"))
            .collect();
        assert_eq!(reqs_fallback, vec!["GET /session/sid-clear/element/active"]);
        assert_eq!(wda.session_id.lock().await.as_deref(), Some("sid-clear"));

        handle.abort();
    }

    #[tokio::test]
    async fn wda_stale_session_retry_is_strict_about_404_invalid_session_id() {
        let mode = Arc::new(AtomicU64::new(0));
        let mode_bg = Arc::clone(&mode);
        let session_counter = Arc::new(AtomicU64::new(1));
        let counter_bg = Arc::clone(&session_counter);

        let (url, calls, handle) = spawn_mock_wda_server(move |method, path, _body| {
            if method == "POST" && path == "/session" {
                let n = counter_bg.fetch_add(1, Ordering::SeqCst) + 1;
                return (
                    200,
                    serde_json::json!({ "sessionId": format!("sid-{n}"), "value": {} }).to_string(),
                );
            }
            match mode_bg.load(Ordering::SeqCst) {
                // 0: HTTP 500 with misleading "session does not exist" substring after dispatch
                0 => (
                    500,
                    serde_json::json!({
                        "value": {
                            "error": "unknown error",
                            "message": "after dispatch: testmanagerd session does not exist"
                        }
                    })
                    .to_string(),
                ),
                // 1: HTTP 404 unknown command (e.g. unsupported /wda/doubleTap)
                1 => (
                    404,
                    serde_json::json!({
                        "value": {
                            "error": "unknown command",
                            "message": "Unhandled endpoint /wda/doubleTap"
                        }
                    })
                    .to_string(),
                ),
                // 2: HTTP 404 W3C invalid session id on sid-1 -> succeeds on sid-2
                2 if path.starts_with("/session/sid-1/") => (
                    404,
                    serde_json::json!({
                        "value": {
                            "error": "invalid session id",
                            "message": "Session does not exist"
                        }
                    })
                    .to_string(),
                ),
                // 3: Legacy HTTP 404 with NO value.error and exact "Session does not exist"
                3 if path.starts_with("/session/sid-2/") => (
                    404,
                    serde_json::json!({
                        "value": {
                            "message": "Session does not exist"
                        }
                    })
                    .to_string(),
                ),
                _ => (200, serde_json::json!({ "value": null }).to_string()),
            }
        })
        .await;

        let wda = WdaHttpBackend::from_url(&url).unwrap();
        *wda.session_id.lock().await = Some("sid-1".to_string());

        // 1. HTTP 500 with "session does not exist" substring -> ZERO retry (exactly one POST).
        let err_500 = PhoneBackend::tap(&wda, 1000, 1000)
            .await
            .expect_err("HTTP 500 must not retry");
        assert_eq!(err_500.code(), "WDA_HTTP_ERROR");
        assert_eq!(wda.session_id.lock().await.as_deref(), Some("sid-1"));
        let paths_500: Vec<String> = calls
            .lock()
            .await
            .iter()
            .map(|(m, p, _)| format!("{m} {p}"))
            .collect();
        assert_eq!(paths_500, vec!["POST /session/sid-1/wda/tap/0"]);

        // 2. HTTP 404 unknown command -> ZERO retry and cached session preserved.
        calls.lock().await.clear();
        mode.store(1, Ordering::SeqCst);
        let err_404_cmd = PhoneBackend::double_tap(&wda, 1000, 1000)
            .await
            .expect_err("404 unknown command must not retry");
        assert_eq!(err_404_cmd.code(), "WDA_HTTP_ERROR");
        assert_eq!(wda.session_id.lock().await.as_deref(), Some("sid-1"));
        let paths_404_cmd: Vec<String> = calls
            .lock()
            .await
            .iter()
            .map(|(m, p, _)| format!("{m} {p}"))
            .collect();
        assert_eq!(paths_404_cmd, vec!["POST /session/sid-1/wda/doubleTap"]);

        // 3. HTTP 404 W3C "invalid session id" -> invalidates, recreates sid-2, retries once.
        calls.lock().await.clear();
        mode.store(2, Ordering::SeqCst);
        PhoneBackend::tap(&wda, 1000, 1000).await.unwrap();
        assert_eq!(wda.session_id.lock().await.as_deref(), Some("sid-2"));
        let paths_404_inv: Vec<String> = calls
            .lock()
            .await
            .iter()
            .map(|(m, p, _)| format!("{m} {p}"))
            .collect();
        assert_eq!(
            paths_404_inv,
            vec![
                "POST /session/sid-1/wda/tap/0",
                "POST /session",
                "POST /session/sid-2/wda/tap/0",
            ]
        );

        // 4. Legacy HTTP 404 with no value.error and exact "Session does not exist" -> recreates sid-3.
        calls.lock().await.clear();
        mode.store(3, Ordering::SeqCst);
        PhoneBackend::tap(&wda, 1000, 1000).await.unwrap();
        assert_eq!(wda.session_id.lock().await.as_deref(), Some("sid-3"));

        handle.abort();
    }

    #[tokio::test]
    async fn wda_concurrent_stale_session_recovery_creates_only_one_session() {
        let session_creates = Arc::new(AtomicU64::new(0));
        let creates_bg = Arc::clone(&session_creates);
        let (url, calls, handle) = spawn_mock_wda_server(move |method, path, _body| {
            if method == "POST" && path == "/session" {
                let n = creates_bg.fetch_add(1, Ordering::SeqCst) + 1;
                std::thread::sleep(Duration::from_millis(40));
                return (
                    200,
                    serde_json::json!({ "sessionId": format!("sid-fresh-{n}"), "value": {} })
                        .to_string(),
                );
            }
            if path.starts_with("/session/sid-stale/") {
                return (
                    404,
                    serde_json::json!({
                        "value": {
                            "error": "invalid session id",
                            "message": "Session does not exist"
                        }
                    })
                    .to_string(),
                );
            }
            if path.starts_with("/session/sid-fresh-1/") {
                return (200, serde_json::json!({ "value": null }).to_string());
            }
            (404, "{}".to_string())
        })
        .await;

        let wda = Arc::new(WdaHttpBackend::from_url(&url).unwrap());
        *wda.session_id.lock().await = Some("sid-stale".to_string());

        let (r1, r2) = tokio::join!(
            PhoneBackend::tap(wda.as_ref(), 1000, 1000),
            PhoneBackend::tap(wda.as_ref(), 2000, 2000),
        );
        r1.unwrap();
        r2.unwrap();

        assert_eq!(
            session_creates.load(Ordering::SeqCst),
            1,
            "two concurrent stale-session recoveries must create only ONE fresh session"
        );
        assert_eq!(wda.session_id.lock().await.as_deref(), Some("sid-fresh-1"));

        let session_posts = calls
            .lock()
            .await
            .iter()
            .filter(|(m, p, _)| m == "POST" && p == "/session")
            .count();
        assert_eq!(session_posts, 1);

        handle.abort();
    }

    #[tokio::test]
    async fn wda_type_text_clear_fails_closed_on_errors_and_refetches_active_element_on_session_expiry()
     {
        // 0 = /clear returns 500
        // 1 = /element/active returns 500
        // 2 = session expires between /element/active (sid-1 -> elem-old) and /clear -> re-fetches elem-new on sid-2
        let mode = Arc::new(AtomicU64::new(0));
        let mode_bg = Arc::clone(&mode);
        let session_counter = Arc::new(AtomicU64::new(1));
        let counter_bg = Arc::clone(&session_counter);

        let (url, calls, handle) = spawn_mock_wda_server(move |method, path, _body| {
            if method == "POST" && path == "/session" {
                let n = counter_bg.fetch_add(1, Ordering::SeqCst) + 1;
                return (
                    200,
                    serde_json::json!({ "sessionId": format!("sid-{n}"), "value": {} }).to_string(),
                );
            }
            match mode_bg.load(Ordering::SeqCst) {
                0 => {
                    if method == "GET" && path == "/session/sid-1/element/active" {
                        return (
                            200,
                            serde_json::json!({
                                "value": { "element-6066-11e4-a52e-4f735466cecf": "elem-1" }
                            })
                            .to_string(),
                        );
                    }
                    if method == "POST" && path == "/session/sid-1/element/elem-1/clear" {
                        return (
                            500,
                            serde_json::json!({
                                "value": { "error": "unknown error", "message": "clear failed" }
                            })
                            .to_string(),
                        );
                    }
                }
                1 => {
                    if method == "GET" && path == "/session/sid-1/element/active" {
                        return (
                            500,
                            serde_json::json!({
                                "value": { "error": "unknown error", "message": "ax crashed" }
                            })
                            .to_string(),
                        );
                    }
                }
                2 => {
                    if method == "GET" && path == "/session/sid-1/element/active" {
                        return (
                            200,
                            serde_json::json!({
                                "value": { "element-6066-11e4-a52e-4f735466cecf": "elem-old" }
                            })
                            .to_string(),
                        );
                    }
                    if method == "POST" && path == "/session/sid-1/element/elem-old/clear" {
                        return (
                            404,
                            serde_json::json!({
                                "value": {
                                    "error": "invalid session id",
                                    "message": "Session does not exist"
                                }
                            })
                            .to_string(),
                        );
                    }
                    if method == "GET" && path == "/session/sid-2/element/active" {
                        return (
                            200,
                            serde_json::json!({
                                "value": { "element-6066-11e4-a52e-4f735466cecf": "elem-new" }
                            })
                            .to_string(),
                        );
                    }
                    if method == "POST" && path == "/session/sid-2/element/elem-new/clear" {
                        return (200, serde_json::json!({ "value": null }).to_string());
                    }
                    if method == "POST" && path == "/session/sid-2/wda/keys" {
                        return (200, serde_json::json!({ "value": null }).to_string());
                    }
                }
                _ => {}
            }
            (404, "{}".to_string())
        })
        .await;

        let wda = WdaHttpBackend::from_url(&url).unwrap();
        *wda.session_id.lock().await = Some("sid-1".to_string());

        // 1. /element/{id}/clear returns HTTP 500 -> WDA_CLEAR_FAILED, /wda/keys NOT called.
        let err_clear_500 = PhoneBackend::type_text(&wda, "hello", "auto", true, false)
            .await
            .expect_err("/clear 500 must fail closed");
        assert_eq!(err_clear_500.code(), "WDA_CLEAR_FAILED");
        let reqs_1: Vec<String> = calls
            .lock()
            .await
            .iter()
            .map(|(m, p, _)| format!("{m} {p}"))
            .collect();
        assert_eq!(
            reqs_1,
            vec![
                "GET /session/sid-1/element/active",
                "POST /session/sid-1/element/elem-1/clear",
            ]
        );
        assert!(
            !reqs_1.iter().any(|r| r.contains("/wda/keys")),
            "/wda/keys must never be called after failed clear"
        );

        // 2. /element/active returns HTTP 500 -> WDA_CLEAR_FAILED, /wda/keys NOT called.
        calls.lock().await.clear();
        mode.store(1, Ordering::SeqCst);
        let err_active_500 = PhoneBackend::type_text(&wda, "hello", "auto", true, false)
            .await
            .expect_err("/element/active 500 must fail closed");
        assert_eq!(err_active_500.code(), "WDA_CLEAR_FAILED");
        let reqs_2: Vec<String> = calls
            .lock()
            .await
            .iter()
            .map(|(m, p, _)| format!("{m} {p}"))
            .collect();
        assert_eq!(reqs_2, vec!["GET /session/sid-1/element/active"]);

        // 3. Session expires between /element/active and /clear -> re-fetches /element/active
        //    under fresh sid-2 and clears elem-new before /wda/keys.
        calls.lock().await.clear();
        mode.store(2, Ordering::SeqCst);
        PhoneBackend::type_text(&wda, "fresh", "auto", true, false)
            .await
            .unwrap();
        let reqs_3: Vec<String> = calls
            .lock()
            .await
            .iter()
            .map(|(m, p, _)| format!("{m} {p}"))
            .collect();
        assert_eq!(
            reqs_3,
            vec![
                "GET /session/sid-1/element/active",
                "POST /session/sid-1/element/elem-old/clear",
                "POST /session",
                "GET /session/sid-2/element/active",
                "POST /session/sid-2/element/elem-new/clear",
                "POST /session/sid-2/wda/keys",
            ]
        );
        assert_eq!(wda.session_id.lock().await.as_deref(), Some("sid-2"));

        handle.abort();
    }

    #[tokio::test]
    async fn wda_type_text_clear_transport_failure_marks_unknown_outcome_and_skips_keys() {
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let recorded = Arc::new(Mutex::new(Vec::<String>::new()));
        let recorded_bg = Arc::clone(&recorded);
        let handle = tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let recorded_req = Arc::clone(&recorded_bg);
                tokio::spawn(async move {
                    let mut raw = Vec::new();
                    let mut tmp = [0u8; 4096];
                    let hdr_end = loop {
                        let Ok(n) = stream.read(&mut tmp).await else {
                            return;
                        };
                        if n == 0 {
                            return;
                        }
                        raw.extend_from_slice(&tmp[..n]);
                        if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                            break pos;
                        }
                    };
                    let hdr = String::from_utf8_lossy(&raw[..hdr_end]);
                    let req_line = hdr.lines().next().unwrap_or_default();
                    let mut parts = req_line.split_whitespace();
                    let method = parts.next().unwrap_or_default();
                    let path = parts.next().unwrap_or_default();
                    recorded_req.lock().await.push(format!("{method} {path}"));
                    if method == "GET" && path == "/session/sid-1/element/active" {
                        let body = serde_json::json!({
                            "value": { "element-6066-11e4-a52e-4f735466cecf": "elem-drop" }
                        })
                        .to_string();
                        let wire = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        );
                        let _ = stream.write_all(wire.as_bytes()).await;
                        let _ = stream.flush().await;
                    } else {
                        // Drop connection without HTTP response to simulate post-dispatch transport failure.
                        drop(stream);
                    }
                });
            }
        });

        let wda = WdaHttpBackend::from_url(format!("http://{addr}")).unwrap();
        *wda.session_id.lock().await = Some("sid-1".to_string());

        let err = PhoneBackend::type_text(&wda, "payload", "auto", true, false)
            .await
            .expect_err("transport drop on /clear must fail closed");
        assert_eq!(err.code(), "WDA_CLEAR_FAILED");
        assert!(
            err.is_unknown_outcome(),
            "post-dispatch transport failure on /clear must carry outcome: unknown"
        );
        let reqs = recorded.lock().await.clone();
        assert_eq!(
            reqs,
            vec![
                "GET /session/sid-1/element/active",
                "POST /session/sid-1/element/elem-drop/clear",
            ]
        );

        handle.abort();
    }

    #[tokio::test]
    async fn wda_empty_2xx_and_empty_json_return_zero_elements_and_do_not_bump_ax_seq() {
        for empty_payload in [
            serde_json::json!({}),
            serde_json::json!({"value": null}),
            serde_json::json!({"value": {}}),
            serde_json::json!({"value": ""}),
            serde_json::json!({"sessionId": "sid-1", "status": 0}),
        ] {
            let screen = parse_wda_json_tree_into_ax(&empty_payload);
            assert!(
                screen.elements.is_empty(),
                "empty WDA payload {empty_payload} must return 0 elements, got {:?}",
                screen.elements
            );
            assert_eq!(screen.element_count, 0);
            assert_eq!(screen.width, 0.0);
            assert_eq!(screen.height, 0.0);
        }

        // Live HTTP 200 with empty body or `{}` must fail closed without bumping ax_seq or clobbering point_size.
        let mode = Arc::new(AtomicU64::new(0));
        let mode_bg = Arc::clone(&mode);
        let (url, _calls, handle) = spawn_mock_wda_server(move |method, path, _body| {
            if method == "GET" && path.contains("/source") {
                return match mode_bg.load(Ordering::SeqCst) {
                    0 => (200, String::new()),
                    _ => (200, "{}".to_string()),
                };
            }
            (404, "{}".to_string())
        })
        .await;

        let wda = WdaHttpBackend::from_url(&url).unwrap();
        *wda.point_size.lock().await = (375.0, 812.0);

        let err_empty_body = PhoneBackend::read_ax(&wda, None, false, false, false)
            .await
            .expect_err("empty 2xx body must not fabricate a synthetic AX element");
        assert_eq!(err_empty_body.code(), "WDA_EMPTY_AX_TREE");
        assert_eq!(wda.ax_seq.load(Ordering::Relaxed), 0);
        assert_eq!(*wda.point_size.lock().await, (375.0, 812.0));

        mode.store(1, Ordering::SeqCst);
        let err_empty_obj = PhoneBackend::read_ax(&wda, None, false, false, false)
            .await
            .expect_err("empty `{}` 2xx body must not fabricate a synthetic AX element");
        assert_eq!(err_empty_obj.code(), "WDA_EMPTY_AX_TREE");
        assert_eq!(wda.ax_seq.load(Ordering::Relaxed), 0);
        assert_eq!(*wda.point_size.lock().await, (375.0, 812.0));

        handle.abort();
    }

    #[test]
    fn wda_offscreen_scrollable_child_does_not_inflate_viewport_dimensions() {
        // Reproduces the 375x812 -> 393x1444 distortion seen on disk when a scrollable list row
        // at y=1400 (h=44) sits inside an iPhone 13 mini 375x812 root application/window.
        let tree = serde_json::json!({
            "value": {
                "type": "XCUIElementTypeApplication",
                "name": "Settings",
                "bundleId": "com.apple.Preferences",
                "rect": { "x": 0.0, "y": 0.0, "width": 375.0, "height": 812.0 },
                "isEnabled": true,
                "isVisible": true,
                "children": [
                    {
                        "type": "XCUIElementTypeWindow",
                        "rect": { "x": 0.0, "y": 0.0, "width": 375.0, "height": 812.0 },
                        "isEnabled": true,
                        "isVisible": true,
                        "children": [
                            {
                                "type": "XCUIElementTypeCell",
                                "label": "Offscreen Row Hidden",
                                "rect": { "x": 0.0, "y": 1400.0, "width": 375.0, "height": 44.0 },
                                "isEnabled": true,
                                "isVisible": false
                            },
                            {
                                "type": "XCUIElementTypeCell",
                                "label": "Scrollable Row Below Fold",
                                "rect": { "x": 0.0, "y": 1400.0, "width": 393.0, "height": 44.0 },
                                "isEnabled": true,
                                "isVisible": true
                            }
                        ]
                    }
                ]
            }
        });
        let screen = parse_wda_json_tree_into_ax(&tree);
        assert_eq!(screen.width, 375.0);
        assert_eq!(screen.height, 812.0);
        assert_eq!(screen.elements.len(), 4);

        // When application lacks a rect, fall back to the primary visible window rect (still
        // refusing offscreen child inflation).
        let window_only_tree = serde_json::json!({
            "value": {
                "type": "XCUIElementTypeApplication",
                "name": "Demo",
                "children": [
                    {
                        "type": "XCUIElementTypeWindow",
                        "rect": { "x": 0.0, "y": 0.0, "width": 393.0, "height": 852.0 },
                        "isVisible": true,
                        "children": [
                            {
                                "type": "XCUIElementTypeCell",
                                "label": "Deep Row",
                                "rect": { "x": 0.0, "y": 1400.0, "width": 393.0, "height": 44.0 },
                                "isVisible": true
                            }
                        ]
                    }
                ]
            }
        });
        let win_screen = parse_wda_json_tree_into_ax(&window_only_tree);
        assert_eq!(win_screen.width, 393.0);
        assert_eq!(win_screen.height, 852.0);
    }
}

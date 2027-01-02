//! High-level iOS device discovery and CoreDevice / Lockdown / RSD session manager.
//!
//! All iOS-specific wire protocol details (usbmuxd, CoreDeviceProxy, userspace TCP tunnel,
//! RemotePairing Wi-Fi TLS-PSK, tunneld, RSD, RemoteXPC, IndigoHID, UniversalHID,
//! PasteboardService, ScreenCaptureService, DisplayService, AppService, FileService,
//! AFC, SpringBoardServices, MobileImageMounter, OsTraceRelay, and RemoteAX DTX) are
//! cleanly encapsulated here so `agent-iphone-core` exposes a platform-neutral backend API.

use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use idevice::provider::{RsdProvider, UsbmuxdProvider};
use idevice::remote_pairing::{
    RemotePairingClient, RemotePairingLockdownService, RpPairingFile, RpPairingSocket,
    tunnel as rp_tunnel,
};
use idevice::rsd::RsdHandshake;
use idevice::services::afc::{AfcClient, opcode::AfcFopenMode};
use idevice::services::amfi::AmfiClient;
use idevice::services::core_device::{
    AppServiceClient, ButtonState, ConfigurationServiceClient, CoreDeviceServiceClient,
    DataInclusionPolicy, DigitizerEdge, DigitizerEventType, DigitizerTarget, DisplayServiceClient,
    FileServiceClient, GENERAL_PASTEBOARD, ImageFormat, IndigoHidClient, KeyboardUsage,
    LocationServiceClient, OrientationServiceClient, PasteboardServiceClient, PasteboardSnapshot,
    RotationDirection, ScreenCaptureServiceClient, TOUCHSCREEN_STATE_CONTACT,
    TOUCHSCREEN_STATE_RELEASE, TouchscreenContact, UniversalHidServiceClient, UserInterfaceStyle,
};
use idevice::services::core_device_proxy::CoreDeviceProxy;
use idevice::services::crashreportcopymobile::CrashReportCopyMobileClient;
use idevice::services::diagnostics_relay::DiagnosticsRelayClient;
use idevice::services::dvt::location_simulation::LocationSimulationClient;
use idevice::services::dvt::remote_server::RemoteServerClient;
use idevice::services::heartbeat::HeartbeatClient;
use idevice::services::house_arrest::HouseArrestClient;
use idevice::services::lockdown::LockdownClient;
use idevice::services::mobile_image_mounter::ImageMounter;
use idevice::services::notification_proxy::{
    NotificationProxyClient, RemoteNotificationProxyClient,
};
use idevice::services::os_trace_relay::OsTraceRelayClient;
use idevice::services::pcapd::PcapdClient;
use idevice::services::springboardservices::SpringBoardServicesClient;
use idevice::tcp::handle::AdapterHandle;
use idevice::usbmuxd::Connection as UsbmuxConnection;
use idevice::{IdeviceService, RemoteXpcClient, RsdService, xpc};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::{Mutex, mpsc, oneshot};
use tracing::{debug, warn};

use crate::amfi::{
    AMFI_RSD_SERVICE, AMFI_SERVICE, get_developer_mode_status, reveal_developer_mode,
};
use crate::app_package::{
    AppInstallSummary, InstallationProxyRsdOrUsb, prepare_ipa_package_async,
    resolve_url_target_app, stage_and_install_ipa, validate_url,
};
use crate::ax_archive::KaValue;
use crate::ax_tree::{AxAction, AxScreen, ObjKey};
use crate::configuration::{
    DeviceConfigurationSnapshot, DeviceOrientationState, DeviceRotationDirection,
    read_device_configuration, rotate_device_orientation, set_device_increase_contrast,
    set_device_liquid_glass_opacity, set_device_reduce_motion, set_device_reduce_transparency,
    set_device_show_borders, set_device_text_size,
};
use crate::connection_supervisor::{
    ConnectionSupervisor, HeartbeatState, LiveHeartbeatMonitor, RouteCandidate, RouteSource,
    ScopedEndpoint, SessionInvalidationConnector, SupervisorConfig, shared_endpoint_cache,
};
use crate::crashes::{
    BatteryThermalInfo, CrashFilter, CrashReportContent, CrashReportEntry, CrashReportSummary,
    DIAGNOSTICS_RELAY_SERVICE, filter_crash_entries, get_battery_thermal_info, infer_process_name,
    is_crash_report_filename, list_crash_reports_afc, parse_crash_summary, read_crash_report_afc,
};
use crate::ddi::{mount_cryptex1_bundle_rsd, query_installed_cryptexes_rsd};
use crate::display_stream::{
    ActiveRecording, DisplayStreamMode, HidAuthGate, LiveAudioPacket, LiveHevcFrame,
    MediaTapAction, RecordingStatus, StreamHealth, default_hid_gate_stream_mode,
    is_coredevice_error_9022, normalize_png_16bit_to_8bit_async, plan_media_tap_transition,
    reap_orphaned_display_streams, start_screen_media_stream_with_mode,
    start_screen_media_stream_with_timeout,
};
use crate::dvt_services::{
    ConditionInducerGroupInfo, EnergyMetrics, GraphicsMetrics, SysmonMetrics,
    disable_condition_inducer, enable_condition_inducer, list_condition_inducers,
    sample_energy_metrics, sample_graphics_metrics, sample_sysmon_metrics,
};
use crate::error::{ProtocolError, ProtocolResult};
use crate::hid_keys::{
    HardwareButton, INDIGO_KEEP_AWAKE_USAGE_CODE, INDIGO_KEEP_AWAKE_USAGE_PAGE, MOD_LEFT_GUI,
    MOD_LEFT_SHIFT, ascii_char_to_hid, parse_key_combo, requires_pasteboard_typing,
};
use crate::live_activity::{LiveActivityInfo, extract_live_activities};
use crate::lockstate::{
    AxProbeSignal, EffectiveLockClassification, EffectiveLockInputs, LockStateResult,
    classify_effective_lock_state, classify_lock_from_ax, evaluate_effective_lock_state,
    fallback_on_lockstate_error, parse_lockstate_response,
};
use crate::pairing::{
    DEFAULT_WIFI_PAIRING_PORT, SavedWifiEndpoint, discover_cached_remote_pairings,
    format_missing_remote_pairing_error, list_saved_wifi_endpoints, load_rp_pairing_file_async,
    remote_pairing_file_path, save_rp_pairing_file_async, system_hostname_for_pairing,
};
use crate::pasteboard_pool::{
    PasteboardBackup, PasteboardPool, PasteboardPoolConfig, PasteboardPoolSnapshot,
    PasteboardReader, PasteboardSourceMetadata, PasteboardWriteItem, PasteboardWriteReceipt,
    PasteboardWriter, build_set_pasteboard_xpc,
};
use crate::preflight::{PreflightReport, PreflightSnapshot, RsdServiceEntry, evaluate_preflight};
use crate::push_engine::{
    COREDEVICE_FEATURE_FETCH_DDI_METADATA, CoreDevicePushCapabilities,
    DTMOTIOND_FEATURE_ORIENTATION_CONTROL, DTMOTIOND_FEATURE_SIMULATE_SHAKE, DTMOTIOND_SERVICE,
    DarwinNotificationName, DarwinPushEngine, DarwinPushEvent, DarwinPushSnapshot, DisplayAodState,
};
use crate::remote_ax::{AxReadOptions, REMOTE_AX_SERVICE, RemoteAxConnection};
use crate::syslog::{SyslogEntry, SyslogFilter, SyslogHandle, SyslogStatus};
use crate::tailnet::{
    RemotePairingPortSource, TAILNET_PORT_ENV, TailnetTarget, probe_remote_pairing_tcp_preflight,
};
use crate::traffic::{TrafficCaptureReport, capture_pcapd_traffic};
use crate::types::{
    AppInfoEntry, DeviceClass, DiscoveredDevice, FileDomain, FileTransport, IconEntry, Orientation,
    PhysicalDeviceInfo, parse_springboard_icon_state, plist_to_json,
};
use crate::verified_input::{
    DEFAULT_DOUBLE_TAP_HOLD, DEFAULT_TAP_HOLD_SECS, GestureGeometryFence, HidWarmupPolicy,
    HidWarmupReceipt, RECOMMENDED_PASTE_SETTLE_DELAY, TOUCH_POST_RELEASE_SETTLE,
    sanitize_tap_hold_secs,
};
use crate::webview_cdp::{
    CdpEvalResult, WEBINSPECTOR_RSD_SERVICE, WEBINSPECTOR_SERVICE, WebInspectorApp, WebViewTarget,
    run_webinspector_eval_over_stream, run_webinspector_inspect_rich_over_stream,
    run_webinspector_list_over_stream,
};
use crate::wifi_discovery::{
    DiscoveredWifiService, match_remote_pairing_service, probe_ios_wifi_mdns,
};

const DEVICE_INFO_SERVICE: &str = "com.apple.coredevice.deviceinfo";
const DEFAULT_TUNNELD_ADDR: &str = "127.0.0.1:49151";
const CLIENT_LABEL: &str = "agent-iphone-rs";

/// Default per-RPC I/O timeout for `ProtocolSession` CoreDevice/RSD/usbmuxd calls.
pub const DEFAULT_IO_TIMEOUT_SECS: u64 = 20;

/// Capped TCP MSS for USB `CoreDeviceProxy` software tunnels (`8192 - 60 = 8132`).
///
/// Caps segment size below the 64 KiB `jktcp` default so USB bulk writes and TLS records stay
/// well-framed without fragmentation stalls.
pub const USB_TUNNEL_MSS: usize = 8192 - 60;

/// Path-MTU-aware TCP MSS ceiling for Tailscale / WireGuard tunnels (`1280 - 60 = 1220`).
pub const TAILSCALE_TUNNEL_MSS: usize = 1280 - 60;

/// Path-MTU-aware TCP MSS ceiling for LAN Wi-Fi tunnels (`1500 - 60 = 1440`).
pub const WIFI_LAN_TUNNEL_MSS: usize = 1500 - 60;

/// Minimum safe TCP MSS floor (RFC 879).
pub const MIN_TUNNEL_MSS: usize = 536;

/// Sentinel coordinate sent in a `TOUCHSCREEN_STATE_RELEASE` primer report when opening a fresh
/// `UniversalHidServiceClient` so `dtuhidd` initializes cleanly with zero active contacts.
pub const TOUCH_PRIMER_COORD: u16 = 65_535;

/// Initial hold after landing two-finger pinch contacts so iOS gesture recognizers latch cleanly.
pub const PINCH_INITIAL_HOLD: Duration = Duration::from_millis(40);

/// Number of stationary hold frames sent at the final pinch coordinates before lifting fingers.
pub const PINCH_LIFT_SETTLE_FRAMES: usize = 4;

/// Interval between each pinch lift-settle frame (`4 × 30 ms = 120 ms`).
pub const PINCH_LIFT_SETTLE_INTERVAL: Duration = Duration::from_millis(30);

/// Brief hold at the destination of a drag/scroll before releasing contact to damp fling inertia.
pub const DRAG_RELEASE_SETTLE: Duration = Duration::from_millis(20);

/// Environment variable selecting the CoreDevice touch injection transport:
/// `auto` (default: prefer `IndigoHidClient::send_digitizer` when advertised in RSD, falling back
/// to `UniversalHidServiceClient::send_touchscreen`), `indigo`, or `universal`.
pub const TOUCH_TRANSPORT_ENV: &str = "AGENT_IPHONE_TOUCH_TRANSPORT";

/// RSD service identifier for CoreDevice Indigo HID (`IndigoDigitizerEvent` / hardware buttons).
pub const INDIGO_HID_SERVICE_NAME: &str = "com.apple.coredevice.hid.indigo";

/// Post-release flush delay for one-way `IndigoDigitizerEvent` messages so `dtuhidd` dispatches
/// the final `End` event before a one-shot CLI process closes its TCP channel.
pub const INDIGO_POST_RELEASE_SETTLE: Duration = Duration::from_millis(100);

/// CoreDevice touch injection transport policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TouchTransport {
    /// Prefer `IndigoHidClient::send_digitizer` (`com.apple.coredevice.hid.indigo`, normalized
    /// `[0.0..=1.0]` coordinates) when advertised in the RSD handshake, automatically falling back
    /// to `UniversalHidServiceClient::send_touchscreen` when Indigo is unavailable.
    #[default]
    Auto,
    /// Force `IndigoHidClient::send_digitizer` (`com.apple.coredevice.hid.indigo`).
    Indigo,
    /// Force `UniversalHidServiceClient::send_touchscreen` (`service_id = 257`).
    Universal,
}

/// Parse an optional `AGENT_IPHONE_TOUCH_TRANSPORT` value into a [`TouchTransport`].
pub fn parse_touch_transport(raw: Option<&str>) -> TouchTransport {
    match raw
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("indigo" | "digitizer" | "indigo_digitizer" | "indigo-digitizer") => {
            TouchTransport::Indigo
        }
        Some("universal" | "universalhid" | "universal_hid" | "universal-hid" | "touchscreen") => {
            TouchTransport::Universal
        }
        _ => TouchTransport::Auto,
    }
}

/// Resolve the active [`TouchTransport`] policy from `AGENT_IPHONE_TOUCH_TRANSPORT`.
pub fn default_touch_transport() -> TouchTransport {
    parse_touch_transport(std::env::var(TOUCH_TRANSPORT_ENV).ok().as_deref())
}

/// Resolve a requested [`TouchTransport`] against whether the device's RSD handshake advertises
/// `com.apple.coredevice.hid.indigo`, returning a concrete transport (`Indigo` or `Universal`).
pub const fn resolve_touch_transport_with_indigo_available(
    requested: TouchTransport,
    indigo_available: bool,
) -> TouchTransport {
    match requested {
        TouchTransport::Indigo => TouchTransport::Indigo,
        TouchTransport::Universal => TouchTransport::Universal,
        TouchTransport::Auto => {
            if indigo_available {
                TouchTransport::Indigo
            } else {
                TouchTransport::Universal
            }
        }
    }
}

/// Convert 16-bit physical-panel HID coordinates `(0..=65535)` into the normalized `[0.0..=1.0]`
/// coordinate pair expected by CoreDevice `IndigoDigitizerEvent`.
pub fn hid_u16_to_indigo_normalized(hx: u16, hy: u16) -> (f64, f64) {
    (
        (f64::from(hx) / 65_535.0).clamp(0.0, 1.0),
        (f64::from(hy) / 65_535.0).clamp(0.0, 1.0),
    )
}

/// Bounded TTL for Darwin-generation-keyed lock classification cache entries.
const LOCK_CACHE_TTL: Duration = Duration::from_secs(30);

/// Negative-cache cooldown after an accessibility tree read/probe times out so best-effort
/// preflight probes (`resolve_foreground_context`, `ensure_input_unlocked`, `probe_ax_lock_signal`)
/// do not stall every subsequent `launch_app` / `act` call on AX-unresponsive iOS builds.
const AX_UNHEALTHY_COOLDOWN: Duration = Duration::from_secs(60);

/// Fast re-probe timeout used when re-checking `remoteAXService` after a prior AX timeout on the
/// same session so AX-unresponsive iOS builds do not stall 10–15 s every time a cooldown expires.
const AX_REPROBE_FAST_TIMEOUT: Duration = Duration::from_millis(2500);

/// Minimum AX probe timeout budget required before a timeout is treated as an unhealthy-AX
/// circuit-breaker event. Tight best-effort preflight probes (e.g. 400ms–600ms foreground guards)
/// routinely exceed their local budget over healthy Wi-Fi CoreDevice tunnels (~1.2–1.5s AX RTT)
/// and must not tear down `ax_conn` or arm the 60s–900s cooldown that disables `ax_fast`.
const AX_CIRCUIT_BREAKER_MIN_BUDGET: Duration = Duration::from_millis(1500);

pub(crate) fn should_trip_ax_circuit_breaker(timeout: Duration) -> bool {
    timeout >= AX_CIRCUIT_BREAKER_MIN_BUDGET
}

/// Brief soft cooldown used after the *first* full-budget AX timeout on a session where AX
/// has already succeeded at least once (`ever_succeeded == true`). Short-circuits back-to-back
/// preflight probes within the same step (0 ms stall) while letting the very next `observe()`
/// re-probe AX instead of locking out `ax_fast` for 60 s on a single Wi-Fi or sheet-animation spike.
const AX_TRANSIENT_SOFT_COOLDOWN: Duration = Duration::from_secs(3);

/// Exponential AX negative-cache cooldown by consecutive timeout streak (`60s -> 5m -> 15m`).
pub(crate) fn ax_backoff_cooldown(consecutive_timeouts: u32) -> Duration {
    match consecutive_timeouts {
        0 | 1 => AX_UNHEALTHY_COOLDOWN,
        2 => Duration::from_secs(300),
        _ => Duration::from_secs(900),
    }
}

/// Session-aware AX negative-cache cooldown.
///
/// - When AX has never succeeded on this session (`ever_succeeded == false`, e.g. an
///   AX-unresponsive iOS build), the first full-budget timeout immediately arms the
///   `60s -> 5m -> 15m` exponential backoff.
/// - When AX has already succeeded on this session (`ever_succeeded == true`), the first
///   full-budget timeout arms only a brief `3s` soft cooldown (`AX_TRANSIENT_SOFT_COOLDOWN`),
///   requiring **2 consecutive** full-budget timeouts before escalating to the `60s -> 5m -> 15m`
///   long backoff.
pub(crate) fn ax_backoff_cooldown_for_session(
    consecutive_timeouts: u32,
    ever_succeeded: bool,
) -> Duration {
    if ever_succeeded {
        match consecutive_timeouts {
            0 | 1 => AX_TRANSIENT_SOFT_COOLDOWN,
            n => ax_backoff_cooldown(n - 1),
        }
    } else {
        ax_backoff_cooldown(consecutive_timeouts)
    }
}

#[derive(Debug, Default)]
pub(crate) struct AxCircuitBreakerState {
    unhealthy_until: Option<std::time::Instant>,
    consecutive_timeouts: u32,
    ever_succeeded: bool,
}

impl AxCircuitBreakerState {
    pub(crate) fn is_unhealthy_at(&self, now: std::time::Instant) -> bool {
        self.unhealthy_until.is_some_and(|until| now < until)
    }

    pub(crate) fn has_prior_timeout_streak(&self) -> bool {
        self.consecutive_timeouts > 0
    }

    pub(crate) fn note_timeout_at(&mut self, now: std::time::Instant) -> Duration {
        self.consecutive_timeouts = self.consecutive_timeouts.saturating_add(1);
        let cooldown =
            ax_backoff_cooldown_for_session(self.consecutive_timeouts, self.ever_succeeded);
        self.unhealthy_until = Some(now + cooldown);
        cooldown
    }

    pub(crate) fn mark_succeeded(&mut self) {
        self.unhealthy_until = None;
        self.consecutive_timeouts = 0;
        self.ever_succeeded = true;
    }

    /// Clear a transient app-specific AX timeout cooldown (e.g. leaving an infinite
    /// Metal/PencilKit canvas like Apple Freeform via `launch_app` or Home button) while
    /// preserving multi-minute exponential backoff (`>= 300s`) on genuinely AX-broken builds.
    pub(crate) fn reset_transient(&mut self) {
        let transient_limit = if self.ever_succeeded { 2 } else { 1 };
        if self.consecutive_timeouts <= transient_limit {
            self.unhealthy_until = None;
            self.consecutive_timeouts = 0;
        }
    }
}

/// Returns `true` when `DisplayService` media stream setup failed due to a dead/broken tunnel
/// socket (as opposed to an app-level `CoreDevice 9022` or media busy error), meaning the
/// CDTunnel should be evicted and reconnected BEFORE transmitting any HID touch frames.
pub(crate) fn is_fatal_hid_gate_socket_error(err: &ProtocolError) -> bool {
    if matches!(err, ProtocolError::Io(_) | ProtocolError::Timeout(_)) {
        return true;
    }
    let msg = err.to_string().to_ascii_lowercase();
    msg.contains("device socket io failed")
        || msg.contains("connection reset")
        || msg.contains("broken pipe")
        || msg.contains("unexpected eof")
        || msg.contains("not connected")
        || msg.contains("channel closed")
        || msg.contains("timed out")
}

/// Short TTL for cached backlight probes so rapid `launch_app` / `act` sequences do not repeat
/// `getdisplayinfo` every few hundred milliseconds when `getlockstate` is unimplemented.
const BACKLIGHT_PROBE_CACHE_TTL: Duration = Duration::from_secs(5);

/// Minimum per-attempt timeout for Wi-Fi `ScreenCaptureServiceClient` screenshots so high-entropy
/// 16-bit Display-P3 PNG frames (e.g. live Camera / Magnifier viewfinders, ~15–17 MB) finish
/// transferring over Wi-Fi/Tailscale instead of timing out mid-stream at 20 s.
const WIFI_SCREENSHOT_MIN_TIMEOUT: Duration = Duration::from_secs(45);

/// Returns `true` when CoreDevice `ScreenCaptureService` explicitly rejected `requestedFormat`
/// (e.g. `NSCocoaErrorDomain 4864: Cannot initialize ScreenshotImageFormat from invalid String value jpeg`).
/// Such errors are deterministic schema rejections, so reconnecting and retrying JPEG is pointless.
pub fn is_screenshot_format_rejected_error(err: &ProtocolError) -> bool {
    let msg = err.to_string().to_ascii_lowercase();
    msg.contains("screenshotimageformat")
        || msg.contains("requestedformat")
        || msg.contains("invalid string value jpeg")
        || (msg.contains("nscocoaerrordomain") && msg.contains("4864"))
}

/// Returns `true` when CoreDevice `deviceinfo` explicitly reports that `getlockstate` is not
/// implemented on the running iOS build (e.g. iOS 27.2.1 `CoreDevice.ActionError` code 2).
pub fn is_getlockstate_unimplemented_error(err: &ProtocolError) -> bool {
    let msg = err.to_string().to_ascii_lowercase();
    msg.contains("not implemented") && msg.contains("getlockstate")
}

/// Returns `true` when a screenshot attempt failed with a transient transport/socket error that
/// warrants a brief backoff + fresh `ScreenCaptureServiceClient` retry (e.g. Metal/AVCapture
/// surface transition immediately after launching Camera, FaceTime, or Magnifier).
pub fn is_transient_screenshot_error(err: &ProtocolError) -> bool {
    matches!(
        err,
        ProtocolError::Idevice(_)
            | ProtocolError::Io(_)
            | ProtocolError::Connection(_)
            | ProtocolError::Timeout(_)
    ) && !is_screenshot_format_rejected_error(err)
}

/// Compute a path-MTU-aware TCP MSS for a Wi-Fi or Tailscale RemotePairing tunnel.
///
/// Caps Tailscale (`100.64.0.0/10` / `fd7a:115c:a1e0::/48`) to `1220` bytes and standard LAN
/// Wi-Fi to `1440` bytes while respecting any smaller advertised tunnel MTU down to `536` bytes.
pub fn compute_wifi_tunnel_mss(remote_ip: &str, advertised_mtu: u64) -> usize {
    let ip_clean = remote_ip
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split('%')
        .next()
        .unwrap_or("");
    let path_ceiling = if ip_clean
        .parse::<IpAddr>()
        .is_ok_and(crate::tailnet::is_tailnet_ip)
    {
        TAILSCALE_TUNNEL_MSS
    } else {
        WIFI_LAN_TUNNEL_MSS
    };
    if advertised_mtu == 0 {
        return path_ceiling;
    }
    let advertised_mss = (advertised_mtu as usize).min(8192).saturating_sub(60);
    advertised_mss.min(path_ceiling).max(MIN_TUNNEL_MSS)
}

/// Returns `true` only for Darwin notifications that actually imply a foreground UI or lock
/// state transition requiring AX cache invalidation.
///
/// Non-UI notifications such as `RingerState` or background `ApplicationInstalled` are excluded
/// so healthy AX snapshots are not spuriously evicted.
pub const fn darwin_notification_invalidates_ax(notification: &DarwinNotificationName) -> bool {
    matches!(
        notification,
        DarwinNotificationName::FrontmostAppChanged
            | DarwinNotificationName::SpringBoardLockState
            | DarwinNotificationName::SpringBoardHasBlankedScreen
            | DarwinNotificationName::KeybagLockStatus
    )
}

/// Cubic ease-out curve `1 - (1 - t)^3` used to decelerate scroll/drag gestures smoothly.
pub fn ease_out_cubic(t: f64) -> f64 {
    let u = 1.0 - t.clamp(0.0, 1.0);
    1.0 - u * u * u
}

/// Smoothstep curve `3t^2 - 2t^3` used for symmetric two-finger pinch/zoom acceleration.
pub fn smoothstep(t: f64) -> f64 {
    let x = t.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Plan an ease-out decelerating drag/scroll coordinate trajectory from `(x1, y1)` to `(x2, y2)`.
pub fn plan_drag_trajectory(x1: u16, y1: u16, x2: u16, y2: u16, steps: usize) -> Vec<(u16, u16)> {
    let steps = steps.max(2);
    let mut pts = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let eased = ease_out_cubic(i as f64 / steps as f64);
        let cx = (f64::from(x1) + (f64::from(x2) - f64::from(x1)) * eased)
            .round()
            .clamp(0.0, 65535.0) as u16;
        let cy = (f64::from(y1) + (f64::from(y2) - f64::from(y1)) * eased)
            .round()
            .clamp(0.0, 65535.0) as u16;
        pts.push((cx, cy));
    }
    pts
}

/// Resample a multi-point 16-bit HID polyline uniformly by cumulative arc length into
/// `target_samples` touch points (preserving exact first and last endpoints).
///
/// Used by [`ProtocolSession::hid_stroke`] so continuous freehand drawing strokes (e.g. Apple
/// Freeform / PencilKit curves, circles, handwriting) maintain uniform touch velocity across
/// uneven waypoint spacing without mid-stroke finger lifts.
pub fn resample_stroke_path(points: &[(u16, u16)], target_samples: usize) -> Vec<(u16, u16)> {
    if points.len() <= 1 {
        return points.to_vec();
    }
    let n = target_samples.clamp(2, 2000);
    let first = points[0];
    let last = *points.last().unwrap();
    if n == 2 {
        return vec![first, last];
    }

    let mut cum = Vec::with_capacity(points.len());
    cum.push(0.0f64);
    let mut total_len = 0.0f64;
    for pair in points.windows(2) {
        let dx = f64::from(pair[1].0) - f64::from(pair[0].0);
        let dy = f64::from(pair[1].1) - f64::from(pair[0].1);
        total_len += (dx * dx + dy * dy).sqrt();
        cum.push(total_len);
    }
    if total_len <= 1e-6 {
        return vec![first, last];
    }

    let mut out = Vec::with_capacity(n);
    out.push(first);
    let mut seg = 0usize;
    let last_seg = points.len() - 2;
    for i in 1..(n - 1) {
        let target_d = total_len * (i as f64) / ((n - 1) as f64);
        while seg < last_seg && cum[seg + 1] < target_d {
            seg += 1;
        }
        let seg_start = cum[seg];
        let seg_len = (cum[seg + 1] - seg_start).max(1e-9);
        let t = ((target_d - seg_start) / seg_len).clamp(0.0, 1.0);
        let p0 = points[seg];
        let p1 = points[seg + 1];
        let cx = (f64::from(p0.0) + (f64::from(p1.0) - f64::from(p0.0)) * t)
            .round()
            .clamp(0.0, 65535.0) as u16;
        let cy = (f64::from(p0.1) + (f64::from(p1.1) - f64::from(p0.1)) * t)
            .round()
            .clamp(0.0, 65535.0) as u16;
        out.push((cx, cy));
    }
    out.push(last);
    out
}

/// Resample a polyline with sharp-corner preservation and optional corner dwell frames.
///
/// Any interior vertex whose turning angle exceeds `40°` (`cos(θ) < 0.766`, such as polygon
/// corners, star tips, and geometric letter vertices) is preserved at its exact `(u16, u16)`
/// coordinate and optionally repeated `corner_dwell_frames` times so PencilKit's velocity
/// smoother comes to a crisp stop before turning the corner. Smooth curves whose consecutive
/// turning angles stay `<= 40°` (circles, sine waves, Lissajous curves, swooshes) take the
/// pure [`resample_stroke_path`] fast path with zero speed bumps.
pub fn resample_stroke_path_with_corners(
    points: &[(u16, u16)],
    target_samples: usize,
    corner_dwell_frames: usize,
) -> Vec<(u16, u16)> {
    if points.len() <= 2 {
        return resample_stroke_path(points, target_samples);
    }
    let n = target_samples.clamp(2, 2000);
    if n == 2 {
        return vec![points[0], *points.last().unwrap()];
    }

    // Collapse consecutive duplicate points so zero-length segments do not distort turn angles.
    let mut clean: Vec<(u16, u16)> = Vec::with_capacity(points.len());
    for &p in points {
        if clean.last().copied() != Some(p) {
            clean.push(p);
        }
    }
    if clean.len() <= 2 {
        return resample_stroke_path(points, n);
    }

    // Detect sharp interior corners (turning angle > 40° => dot / (|v1||v2|) < cos(40°) ≈ 0.766).
    const SHARP_TURN_COS_THRESHOLD: f64 = 0.766;
    let mut split_indices: Vec<usize> = vec![0];
    for i in 1..(clean.len() - 1) {
        let v1x = f64::from(clean[i].0) - f64::from(clean[i - 1].0);
        let v1y = f64::from(clean[i].1) - f64::from(clean[i - 1].1);
        let v2x = f64::from(clean[i + 1].0) - f64::from(clean[i].0);
        let v2y = f64::from(clean[i + 1].1) - f64::from(clean[i].1);
        let l1 = (v1x * v1x + v1y * v1y).sqrt();
        let l2 = (v2x * v2x + v2y * v2y).sqrt();
        if l1 > 1e-6 && l2 > 1e-6 {
            let cos_theta = ((v1x * v2x + v1y * v2y) / (l1 * l2)).clamp(-1.0, 1.0);
            if cos_theta < SHARP_TURN_COS_THRESHOLD {
                split_indices.push(i);
            }
        }
    }
    split_indices.push(clean.len() - 1);

    if split_indices.len() == 2 {
        // Pure smooth curve — zero sharp corners, use uniform arc-length resampling directly.
        return resample_stroke_path(&clean, n);
    }

    let seg_count = split_indices.len() - 1;
    let mut sub_lens: Vec<f64> = Vec::with_capacity(seg_count);
    let mut total_len = 0.0f64;
    for pair in split_indices.windows(2) {
        let sub = &clean[pair[0]..=pair[1]];
        let mut len = 0.0f64;
        for edge in sub.windows(2) {
            let dx = f64::from(edge[1].0) - f64::from(edge[0].0);
            let dy = f64::from(edge[1].1) - f64::from(edge[0].1);
            len += (dx * dx + dy * dy).sqrt();
        }
        sub_lens.push(len);
        total_len += len;
    }
    if total_len <= 1e-6 {
        return vec![points[0], *points.last().unwrap()];
    }

    let dwell = corner_dwell_frames.min(4);
    let mut out: Vec<(u16, u16)> = Vec::with_capacity(n + (seg_count - 1) * dwell);
    for (idx, pair) in split_indices.windows(2).enumerate() {
        let sub = &clean[pair[0]..=pair[1]];
        let share = ((n as f64) * (sub_lens[idx] / total_len)).round() as usize;
        // Anchor straight edges between sharp corners with >= 2 interior tangent samples
        // (start, 1/3, 2/3, end) so PencilKit's spline smoother cannot bow edges outward.
        let min_edge_samples = if sub_lens[idx] > 400.0 { 4 } else { 2 };
        let sub_samples = share.max(min_edge_samples);
        let resampled = resample_stroke_path(sub, sub_samples);
        if idx == 0 {
            out.extend_from_slice(&resampled);
        } else {
            // Repeat the exact corner vertex `dwell` times so PencilKit arrests velocity before turning.
            if let Some(&corner) = resampled.first() {
                for _ in 0..dwell {
                    out.push(corner);
                }
            }
            out.extend_from_slice(&resampled[1..]);
        }
    }
    if out.len() > 2000 {
        let last = *out.last().unwrap();
        out.truncate(1999);
        out.push(last);
    }
    out
}

/// A single step inside a batched [`ProtocolSession::hid_strokes`] HID timeline:
///
/// - `points.len() >= 2`: continuous polyline stroke (resampled with corner preservation & micro-latch).
/// - `points.len() == 1`: inline fast tap at `points[0]` held for `duration_secs` (clamped `20ms..=2s`),
///   eliminating per-tap IPC/gate/AX overhead for rapid PencilKit tool & color swaps.
/// - `points.is_empty()`: inline sleep pause (`after_ms` or `duration_secs`, clamped `0..=5s`) for
///   modal popover transitions (e.g. iPadOS Color Picker dismiss animation).
#[derive(Debug, Clone)]
pub struct StrokeSegment {
    pub points: Vec<(u16, u16)>,
    pub duration_secs: f64,
    pub samples: Option<usize>,
    /// Optional per-step post-release wait in milliseconds overriding the batch `gap_ms`.
    pub after_ms: Option<u64>,
}

impl StrokeSegment {
    /// Construct an inline fast tap step inside a batched HID timeline.
    pub fn tap(hx: u16, hy: u16, hold_secs: f64, after_ms: Option<u64>) -> Self {
        Self {
            points: vec![(hx, hy)],
            duration_secs: hold_secs,
            samples: None,
            after_ms,
        }
    }

    /// Construct an inline sleep step inside a batched HID timeline.
    pub fn sleep_ms(ms: u64) -> Self {
        Self {
            points: Vec::new(),
            duration_secs: 0.0,
            samples: None,
            after_ms: Some(ms),
        }
    }
}

/// Choose a geometry-aware default HID contact sample count for a stroke polyline.
///
/// - **Straight segments** (2 distinct endpoints or collinear polylines) need only `3..=6`
///   samples proportional to HID arc length because UIKit/PencilKit interpolates linearly
///   between contact points, cutting HID wire traffic 3x-5x on straight lines, grids, rays,
///   text strokes, and SVG `L/H/V` subpaths.
/// - **Piecewise-straight sharp polygons** (every interior vertex turns > 40 deg, such as
///   squares, triangles, stars, lightning bolts, and angular glyphs) allocate `4..=8` samples
///   per edge (at least 2 interior tangent-anchoring points per side) rather than inflating by
///   `duration * 90`, keeping PencilKit corners razor-sharp without bowing edges.
/// - **Smooth curves** (circles, Beziers, arcs, dense freehand) retain smooth `90 Hz`
///   resampling (`8..=1200`, at least `clean.len()`).
pub fn default_stroke_samples(points: &[(u16, u16)], duration_secs: f64) -> usize {
    let clamped_duration = if duration_secs.is_finite() {
        duration_secs.clamp(0.04, 30.0)
    } else {
        0.30
    };
    let mut clean: Vec<(u16, u16)> = Vec::with_capacity(points.len());
    for &p in points {
        if clean.last().copied() != Some(p) {
            clean.push(p);
        }
    }
    if clean.len() <= 1 {
        return 2;
    }
    if clean.len() == 2 {
        let dx = f64::from(clean[1].0) - f64::from(clean[0].0);
        let dy = f64::from(clean[1].1) - f64::from(clean[0].1);
        let dist = (dx * dx + dy * dy).sqrt();
        return ((dist / 8192.0).ceil() as usize + 1).clamp(3, 6);
    }

    const SHARP_TURN_COS_THRESHOLD: f64 = 0.766;
    const COLLINEAR_COS_THRESHOLD: f64 = 0.998;
    let interior_count = clean.len() - 2;
    let mut sharp_count = 0usize;
    let mut collinear_count = 0usize;
    let mut total_len = 0.0f64;
    let mut edge_samples = 1usize;

    for pair in clean.windows(2) {
        let dx = f64::from(pair[1].0) - f64::from(pair[0].0);
        let dy = f64::from(pair[1].1) - f64::from(pair[0].1);
        let len = (dx * dx + dy * dy).sqrt();
        total_len += len;
        let per_edge = ((len / 3500.0).ceil() as usize + 2).clamp(4, 8);
        edge_samples += per_edge - 1;
    }
    for i in 1..(clean.len() - 1) {
        let v1x = f64::from(clean[i].0) - f64::from(clean[i - 1].0);
        let v1y = f64::from(clean[i].1) - f64::from(clean[i - 1].1);
        let v2x = f64::from(clean[i + 1].0) - f64::from(clean[i].0);
        let v2y = f64::from(clean[i + 1].1) - f64::from(clean[i].1);
        let l1 = (v1x * v1x + v1y * v1y).sqrt();
        let l2 = (v2x * v2x + v2y * v2y).sqrt();
        if l1 > 1e-6 && l2 > 1e-6 {
            let cos_theta = ((v1x * v2x + v1y * v2y) / (l1 * l2)).clamp(-1.0, 1.0);
            if cos_theta < SHARP_TURN_COS_THRESHOLD {
                sharp_count += 1;
            } else if cos_theta > COLLINEAR_COS_THRESHOLD {
                collinear_count += 1;
            }
        }
    }

    if collinear_count == interior_count {
        return ((total_len / 8192.0).ceil() as usize + 1).clamp(3, 6);
    }
    if sharp_count == interior_count {
        return edge_samples.clamp(clean.len().max(4), 256);
    }

    ((clamped_duration * 90.0).round() as usize)
        .max(clean.len())
        .clamp(8, 1200)
}

/// Compute the effective stroke duration enforcing a 60 Hz iOS touch-digitizer Nyquist floor
/// for multi-vertex curves and closed micro-loops (`clean.len() >= 4`, such as 10–20 px `'0'`,
/// `'O'`, `'C'`, `'6'`, `'S'` glyphs) so UIKit / PencilKit never coalesces entire sides into a
/// single 16.67 ms display frame, while keeping 2-point straight segments fast down to `40 ms`.
pub fn effective_stroke_duration(points: &[(u16, u16)], requested_secs: f64) -> f64 {
    let base = if requested_secs.is_finite() {
        requested_secs.clamp(0.04, 30.0)
    } else {
        0.30
    };
    let mut distinct_vertices = 0usize;
    let mut prev: Option<(u16, u16)> = None;
    for &p in points {
        if prev != Some(p) {
            distinct_vertices += 1;
            prev = Some(p);
        }
    }
    let min_floor = match distinct_vertices {
        0..=2 => 0.04,
        3 => 0.06,
        n => ((n.min(8) as f64) * 0.015).min(0.12),
    };
    base.max(min_floor).min(30.0)
}

/// Returns `true` when `points` represents a compact multi-vertex micro-stroke (`>= 3` distinct
/// vertices whose bounding box stays below `2200` 16-bit HID units, roughly `<= 75 px` on iPad
/// or `<= 40 px` on iPhone — e.g. `10–30 px` vector typography `'S'`, `'F'`, `'0'`, `'O'`, `'6'`).
///
/// On iOS `UIScrollView` / `PKCanvasView` (such as Apple Freeform), capacitive finger strokes
/// smaller than `PKDrawingGestureRecognizer`'s initial touch-slop window benefit from an active
/// touch-down contact-latch pulse train so the opening segment is never clipped.
pub fn is_micro_stroke(points: &[(u16, u16)]) -> bool {
    let mut clean_count = 0usize;
    let mut prev: Option<(u16, u16)> = None;
    let mut min_x = u16::MAX;
    let mut max_x = 0u16;
    let mut min_y = u16::MAX;
    let mut max_y = 0u16;
    for &p in points {
        if prev != Some(p) {
            clean_count += 1;
            prev = Some(p);
            min_x = min_x.min(p.0);
            max_x = max_x.max(p.0);
            min_y = min_y.min(p.1);
            max_y = max_y.max(p.1);
        }
    }
    if clean_count < 3 {
        return false;
    }
    let width = max_x.saturating_sub(min_x);
    let height = max_y.saturating_sub(min_y);
    width.max(height) < 2200
}

/// For a closed micro-loop (`clean.len() >= 4`, `first == last`, and [`is_micro_stroke`]),
/// returns a short seam-closing overlap waypoint along the opening edge `clean[0] -> clean[1]`
/// (capped at `450` HID units) so tiny closed glyphs (`'0'`, `'O'`, small rings) seal their top
/// For a closed (or near-closed within `80` HID units) micro-loop (`clean.len() >= 4` and
/// [`is_micro_stroke`]), returns a short seam-closing overlap waypoint along the opening edge
/// `clean[0] -> clean[1]` (capped at `450` HID units) so tiny closed glyphs (`'0'`, `'O'`,
/// solid dots, small rings) seal their top seam reliably even under Wi-Fi / Tailscale HID jitter.
pub fn micro_loop_seam_extension(points: &[(u16, u16)]) -> Option<(u16, u16)> {
    if !is_micro_stroke(points) {
        return None;
    }
    let mut clean: Vec<(u16, u16)> = Vec::with_capacity(points.len());
    for &p in points {
        if clean.last().copied() != Some(p) {
            clean.push(p);
        }
    }
    if clean.len() < 4 {
        return None;
    }
    let first = clean[0];
    let last = *clean.last().unwrap();
    let close_dx = f64::from(last.0) - f64::from(first.0);
    let close_dy = f64::from(last.1) - f64::from(first.1);
    if (close_dx * close_dx + close_dy * close_dy).sqrt() > 80.0 {
        return None;
    }
    let p0 = clean[0];
    let p1 = clean[1];
    let dx = f64::from(p1.0) - f64::from(p0.0);
    let dy = f64::from(p1.1) - f64::from(p0.1);
    let len = (dx * dx + dy * dy).sqrt();
    if len <= 1e-6 {
        return None;
    }
    let frac = (450.0 / len).min(1.0);
    let ex = (f64::from(p0.0) + dx * frac).round().clamp(0.0, 65535.0) as u16;
    let ey = (f64::from(p0.1) + dy * frac).round().clamp(0.0, 65535.0) as u16;
    Some((ex, ey))
}

enum PreparedTimelineStep {
    Sleep {
        wait: Duration,
    },
    Tap {
        x: u16,
        y: u16,
        hold: Duration,
        after: Option<Duration>,
    },
    Stroke {
        trajectory: Vec<(u16, u16)>,
        duration_secs: f64,
        micro_latch: bool,
        after: Option<Duration>,
    },
}

struct PreparedStroke {
    trajectory: Vec<(u16, u16)>,
    duration_secs: f64,
    micro_latch: bool,
}

fn prepare_stroke_trajectory(
    points: &[(u16, u16)],
    duration_secs: f64,
    samples: Option<usize>,
) -> PreparedStroke {
    let base_dur = effective_stroke_duration(points, duration_secs);
    let micro_latch = is_micro_stroke(points);
    let target_samples = samples
        .unwrap_or_else(|| default_stroke_samples(points, base_dur))
        .clamp(2, 2000);
    // Compact multi-corner micro-strokes (e.g. 'ω' mouths, tiny traced curls) use 1 corner-dwell
    // frame instead of 2 so sharp-vertex anchoring stays crisp without bloating frame count and
    // crushing real motion segments below iOS's 60 Hz touch digitizer cadence.
    let corner_dwell = if micro_latch { 1 } else { 2 };
    let mut trajectory = resample_stroke_path_with_corners(points, target_samples, corner_dwell);
    if let (Some(seam_ext), Some(&last)) = (micro_loop_seam_extension(points), trajectory.last()) {
        if seam_ext != last {
            let seam = resample_stroke_path(&[last, seam_ext], 3);
            trajectory.extend_from_slice(&seam[1..]);
        }
    }
    let dur = if micro_latch {
        // Post-resample 60 Hz pacing floor (~12 ms/step) so PencilKit never coalesces the final
        // 1-2 segments of a multi-corner micro-stroke into a single VSync burst before lift.
        let step_floor = (trajectory.len().saturating_sub(1) as f64) * 0.012;
        base_dur.max(step_floor.min(0.60))
    } else {
        base_dur
    };
    PreparedStroke {
        trajectory,
        duration_secs: dur,
        micro_latch,
    }
}

fn prepare_timeline_step(seg: &StrokeSegment) -> PreparedTimelineStep {
    let after = seg.after_ms.map(|ms| Duration::from_millis(ms.min(5000)));
    match seg.points.len() {
        0 => {
            let wait = after.unwrap_or_else(|| {
                let secs = if seg.duration_secs.is_finite() {
                    seg.duration_secs.clamp(0.0, 5.0)
                } else {
                    0.0
                };
                Duration::from_secs_f64(secs)
            });
            PreparedTimelineStep::Sleep { wait }
        }
        1 => {
            let (x, y) = seg.points[0];
            let hold_secs = if seg.duration_secs.is_finite() && seg.duration_secs > 0.0 {
                seg.duration_secs.clamp(0.02, 2.0)
            } else {
                0.04
            };
            PreparedTimelineStep::Tap {
                x,
                y,
                hold: Duration::from_secs_f64(hold_secs),
                after,
            }
        }
        _ => {
            let prepared = prepare_stroke_trajectory(&seg.points, seg.duration_secs, seg.samples);
            PreparedTimelineStep::Stroke {
                trajectory: prepared.trajectory,
                duration_secs: prepared.duration_secs,
                micro_latch: prepared.micro_latch,
                after,
            }
        }
    }
}

/// Estimate the total UniversalHID touchscreen frames (contact frames + release frame per step)
/// that [`ProtocolSession::hid_strokes`] will transmit for `strokes`.
pub fn estimate_stroke_batch_frames(strokes: &[StrokeSegment]) -> usize {
    strokes
        .iter()
        .map(|seg| match seg.points.len() {
            0 => 0,
            1 => 2,
            _ => {
                let prepared =
                    prepare_stroke_trajectory(&seg.points, seg.duration_secs, seg.samples);
                // micro_latch adds 4 active contact-latch frames at start + 2 active tail-anchor
                // frames at the exact endpoint before release (= 6 extra frames).
                prepared.trajectory.len() + 1 + if prepared.micro_latch { 6 } else { 0 }
            }
        })
        .sum()
}

/// Compute frame-aware extra timeout headroom for a single or batched HID stroke timeline so
/// high-RTT Wi-Fi / Tailscale transports never trip premature timeouts mid-batch.
pub fn stroke_batch_timeout_extra(strokes: &[StrokeSegment], gap_ms: u64) -> Duration {
    let default_gap = Duration::from_millis(gap_ms.clamp(10, 2000));
    let mut pacing = Duration::ZERO;
    let mut total_frames = 0usize;
    for (idx, seg) in strokes.iter().enumerate() {
        let is_last = idx + 1 == strokes.len();
        match prepare_timeline_step(seg) {
            PreparedTimelineStep::Sleep { wait } => {
                pacing += wait;
            }
            PreparedTimelineStep::Tap { hold, after, .. } => {
                total_frames += 2;
                pacing += hold + Duration::from_millis(25);
                if let Some(a) = after {
                    pacing += a;
                } else if !is_last {
                    pacing += default_gap;
                }
            }
            PreparedTimelineStep::Stroke {
                trajectory,
                duration_secs,
                micro_latch,
                after,
            } => {
                total_frames += trajectory.len() + 1 + if micro_latch { 6 } else { 0 };
                pacing += Duration::from_secs_f64(duration_secs)
                    + Duration::from_millis(if micro_latch { 155 } else { 45 });
                if let Some(a) = after {
                    pacing += a;
                } else if !is_last {
                    pacing += default_gap;
                }
            }
        }
    }
    let frame_headroom = Duration::from_millis((total_frames as u64).saturating_mul(35));
    pacing.max(frame_headroom).min(Duration::from_secs(300))
}

/// Plan two-finger pinch/zoom contact frames using iOS-canonical contact IDs `[0, 1]`,
/// smoothstep easing, and [`PINCH_LIFT_SETTLE_FRAMES`] (4) stationary hold frames at the end.
pub fn plan_pinch_contacts(
    cx: u16,
    cy: u16,
    scale: f64,
    rotate_deg: f64,
    steps: usize,
) -> Vec<[TouchscreenContact; 2]> {
    let steps = steps.max(4);
    let base_r = 9000.0f64;
    let start_r = if scale >= 1.0 { base_r * 0.45 } else { base_r };
    let end_r = (start_r * scale).clamp(1500.0, 26000.0);
    let rot_rad = rotate_deg.to_radians();

    let mut frames = Vec::with_capacity(steps + 1 + PINCH_LIFT_SETTLE_FRAMES);
    for i in 0..=steps {
        let eased = smoothstep(i as f64 / steps as f64);
        let r = start_r + (end_r - start_r) * eased;
        let ang = rot_rad * eased;
        let dx = r * ang.cos();
        let dy = r * ang.sin();
        let c0 = TouchscreenContact {
            identity: 0,
            touching: true,
            x: (f64::from(cx) - dx).round().clamp(0.0, 65535.0) as u16,
            y: (f64::from(cy) - dy).round().clamp(0.0, 65535.0) as u16,
        };
        let c1 = TouchscreenContact {
            identity: 1,
            touching: true,
            x: (f64::from(cx) + dx).round().clamp(0.0, 65535.0) as u16,
            y: (f64::from(cy) + dy).round().clamp(0.0, 65535.0) as u16,
        };
        frames.push([c0, c1]);
    }
    if let Some(&final_frame) = frames.last() {
        for _ in 0..PINCH_LIFT_SETTLE_FRAMES {
            frames.push(final_frame);
        }
    }
    frames
}

#[derive(Debug, Clone)]
enum ActiveTouchContacts {
    Single(u16, u16),
    Multi(Vec<TouchscreenContact>),
    IndigoSingle(f64, f64),
    IndigoDual((f64, f64), (f64, f64)),
}

#[derive(Debug, Clone, Copy)]
struct CachedLockClassification {
    classification: EffectiveLockClassification,
    lock_generation: u64,
    backlight_generation: u64,
    cached_at: std::time::Instant,
}

fn cached_lock_is_valid(
    entry: &CachedLockClassification,
    push_alive: bool,
    snap: &DarwinPushSnapshot,
    lock_generation: u64,
    backlight_generation: u64,
    now: std::time::Instant,
    ttl: Duration,
) -> bool {
    push_alive
        && !snap.lock_state_dirty
        && entry.lock_generation == lock_generation
        && entry.backlight_generation == backlight_generation
        && now.saturating_duration_since(entry.cached_at) <= ttl
}
/// Maximum per-item idle timeout when consuming CoreDevice streams (e.g., `stream_apps`).
pub const DEFAULT_STREAM_ITEM_TIMEOUT_SECS: u64 = 8;

/// How long `listprocesses` gets before it is treated as unimplemented.
///
/// A healthy device answers in milliseconds; the bound only exists so a build
/// without the feature fails fast and by name.
const PROCESS_LIST_TIMEOUT: Duration = Duration::from_secs(5);

/// Short backoff before retrying `launch_application(..., kill_existing = false)` after
/// iOS 27.2.1's `CoreDeviceError 10004` race when terminating an existing process.
const LAUNCH_KILL_EXISTING_RETRY_BACKOFF: Duration = Duration::from_millis(450);

/// Periodic interval for probing an active `HidAuthGate` against `DisplayService` so streams
/// silently torn down by iOS (Face ID, StoreKit, Camera, AVAudioSession) are reopened before
/// `dtuhidd` drops subsequent touch reports.
const HID_GATE_REVERIFY_INTERVAL: Duration = Duration::from_secs(5);

/// Bounded timeout for the `HidAuthGate` `get_media_stream_server_status` probe.
const HID_GATE_REVERIFY_TIMEOUT: Duration = Duration::from_secs(2);

/// Returns `true` if `msg` describes CoreDevice's `CoreDeviceError 10004` launch PID lookup failure
/// (`"The process identifier of the launched application could not be determined. It may have already terminated."`).
pub fn is_coredevice_error_10004_message(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    if lower.contains("process identifier of the launched application could not be determined") {
        return true;
    }
    if !lower.contains("coredeviceerror") {
        return false;
    }
    contains_isolated_number(&lower, "10004")
}

fn contains_isolated_number(haystack: &str, needle: &str) -> bool {
    let bytes = haystack.as_bytes();
    let nlen = needle.len();
    let mut start = 0;
    while let Some(rel) = haystack[start..].find(needle) {
        let idx = start + rel;
        let before_ok = idx == 0 || !bytes[idx - 1].is_ascii_digit();
        let after_idx = idx + nlen;
        let after_ok = after_idx >= bytes.len() || !bytes[after_idx].is_ascii_digit();
        if before_ok && after_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}

/// Returns `true` when `err` represents CoreDevice's `10004` launch PID race / immediate-exit error.
pub fn is_coredevice_launch_pid_error(err: &ProtocolError) -> bool {
    match err {
        ProtocolError::AppLaunchFailed {
            code: Some(10004), ..
        } => true,
        other => is_coredevice_error_10004_message(&other.to_string()),
    }
}

/// Best-effort extraction of an integer error code from a `CoreDeviceError::DeviceError` debug string
/// (e.g. `"code": Integer(10004)` or `"code": 10004`).
pub fn extract_coredevice_error_code(detail: &str) -> Option<i64> {
    for marker in [
        "\"code\": Integer(",
        "\"code\": ",
        "code: Integer(",
        "code: ",
    ] {
        if let Some(pos) = detail.find(marker) {
            let rest = &detail[pos + marker.len()..];
            let trimmed = rest.trim_start();
            let end = trimmed
                .find(|c: char| !(c.is_ascii_digit() || c == '-'))
                .unwrap_or(trimmed.len());
            if let Ok(code) = trimmed[..end].parse::<i64>() {
                return Some(code);
            }
        }
    }
    if contains_isolated_number(detail, "10004") {
        return Some(10004);
    }
    None
}

fn is_coredevice_locked_launch_error(detail: &str) -> bool {
    let lower = detail.to_ascii_lowercase();
    lower.contains("device is locked")
        || lower.contains("while locked")
        || lower.contains("passcode locked")
        || lower.contains("cannot launch while locked")
}

fn map_launch_idevice_error(bundle_id: &str, err: idevice::IdeviceError) -> ProtocolError {
    match err {
        idevice::IdeviceError::CoreDevice(
            idevice::services::core_device::CoreDeviceError::DeviceError(detail),
        ) => {
            if is_coredevice_locked_launch_error(&detail) {
                ProtocolError::DeviceLocked {
                    operation: "launch_app".to_string(),
                }
            } else {
                ProtocolError::AppLaunchFailed {
                    bundle_id: bundle_id.to_string(),
                    code: extract_coredevice_error_code(&detail),
                    message: detail,
                }
            }
        }
        other => ProtocolError::Idevice(other),
    }
}

trait LaunchAppAttempt {
    async fn try_launch(&mut self, kill_existing: bool) -> ProtocolResult<u32>;
}

async fn launch_app_with_kill_existing_retry<A: LaunchAppAttempt>(
    attempt: &mut A,
    kill_existing: bool,
    retry_backoff: Duration,
) -> ProtocolResult<u32> {
    match attempt.try_launch(kill_existing).await {
        Ok(pid) => Ok(pid),
        Err(err) if kill_existing && is_coredevice_launch_pid_error(&err) => {
            warn!(
                "launch_app(kill_existing=true) hit CoreDeviceError 10004 race ({err}); \
                 waiting {}ms and retrying once with kill_existing=false",
                retry_backoff.as_millis()
            );
            if !retry_backoff.is_zero() {
                tokio::time::sleep(retry_backoff).await;
            }
            attempt.try_launch(false).await
        }
        Err(err) => Err(err),
    }
}

/// Environment variable for how long to wait for a human to unlock a locked
/// device before giving up (`0` or unset = fail immediately).
pub const WAIT_UNLOCK_ENV: &str = "AGENT_IPHONE_WAIT_UNLOCK_SECS";

/// Parses the unlock wait budget.
///
/// Split out from the environment read so it is testable without mutating
/// process state; `#![forbid(unsafe_code)]` rules that out in Rust 2024.
#[must_use]
pub fn parse_wait_unlock_budget(raw: Option<&str>) -> Duration {
    raw.and_then(|value| value.trim().parse::<f64>().ok())
        .filter(|secs| secs.is_finite() && *secs > 0.0)
        .map_or(Duration::ZERO, Duration::from_secs_f64)
}

/// Environment variable for direct Tailscale WAN IP (`100.64.0.0/10` or `fd7a:115c:a1e0::/48`).
pub const TAILNET_IP_ENV: &str = "AGENT_IPHONE_TAILNET_IP";

/// Configuration options for establishing a `ProtocolSession`.
#[derive(Debug, Clone, Default)]
pub struct ConnectionConfig {
    pub udid: Option<String>,
    pub transport: Option<String>,
    pub wifi_host: Option<String>,
    pub wifi_port: Option<u16>,
    pub tailnet_ip: Option<String>,
    pub tailnet_rtt_ms: Option<u32>,
    pub tunneld_addr: Option<String>,
    pub timeout_secs: Option<u64>,
}

impl ConnectionConfig {
    /// Validate and resolve any configured Tailscale WAN target (`tailnet_ip` or `AGENT_IPHONE_TAILNET_IP`),
    /// honoring explicit `ip:port`, `wifi_port`, `AGENT_IPHONE_TAILNET_PORT` / `AGENT_IPHONE_WIFI_PORT`,
    /// or matching saved dynamic RemotePairing endpoint ports before falling back to the default port.
    pub fn resolved_tailnet_target(&self) -> ProtocolResult<Option<TailnetTarget>> {
        let raw = self
            .tailnet_ip
            .clone()
            .or_else(|| std::env::var(TAILNET_IP_ENV).ok());
        let Some(trimmed) = raw.as_deref().map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(None);
        };
        let mut target = TailnetTarget::build(trimmed, self.tailnet_rtt_ms)?;
        if let Some(port) = self.wifi_port {
            target = target.with_remote_pairing_port(port)?;
        } else if target.remote_pairing_port_source != RemotePairingPortSource::Explicit {
            let tailnet_port_env = std::env::var(TAILNET_PORT_ENV).ok();
            let wifi_port_env = std::env::var("AGENT_IPHONE_WIFI_PORT").ok();
            if let Some(port) =
                parse_tailnet_env_port(tailnet_port_env.as_deref(), wifi_port_env.as_deref())
            {
                target = target.with_remote_pairing_port(port)?;
            }
        }
        if let Some(ref udid) = self.udid {
            target = target.with_udid(udid.clone());
        }
        target = target.resolve_discovered_port(&[], &list_saved_wifi_endpoints());
        Ok(Some(target))
    }

    /// Resolve the effective I/O timeout for CoreDevice / RSD / usbmuxd calls,
    /// scaling automatically with [`TailnetTarget`] RTT profile when connecting over WAN.
    pub fn effective_timeout(&self) -> Duration {
        if let Some(secs) = self.timeout_secs {
            return Duration::from_secs(secs.clamp(1, 300));
        }
        if let Ok(Some(target)) = self.resolved_tailnet_target() {
            return target
                .timeouts
                .io_timeout
                .max(Duration::from_secs(DEFAULT_IO_TIMEOUT_SECS));
        }
        Duration::from_secs(DEFAULT_IO_TIMEOUT_SECS)
    }
}

/// Parse a Tailscale/Wi-Fi RemotePairing port from environment variable strings, filtering out
/// empty or whitespace-only values so an empty `AGENT_IPHONE_TAILNET_PORT=""` never shadows
/// `AGENT_IPHONE_WIFI_PORT`.
pub fn parse_tailnet_env_port(
    tailnet_port_env: Option<&str>,
    wifi_port_env: Option<&str>,
) -> Option<u16> {
    tailnet_port_env
        .filter(|s| !s.trim().is_empty())
        .or_else(|| wifi_port_env.filter(|s| !s.trim().is_empty()))
        .and_then(|s| s.trim().parse::<u16>().ok())
}

async fn with_io_timeout<T, F>(timeout: Duration, op: &str, fut: F) -> ProtocolResult<T>
where
    F: std::future::Future<Output = ProtocolResult<T>>,
{
    tokio::time::timeout(timeout, fut).await.map_err(|_| {
        ProtocolError::Timeout(format!(
            "{op} timed out after {:.1}s",
            timeout.as_secs_f64()
        ))
    })?
}

/// Outcome of draining a CoreDevice async stream with per-item idle and overall timeouts.
#[derive(Debug)]
pub(crate) enum StreamCollectOutcome<T> {
    Complete(Vec<T>),
    StreamError(String),
}

/// Drain a `Stream<Item = Result<T, E>>` enforcing both a per-item idle timeout and an overall
/// deadline so a stalled CoreDevice/usbmuxd stream can never hang indefinitely.
pub(crate) async fn collect_stream_with_timeouts<S, T, E>(
    stream: S,
    item_timeout: Duration,
    total_timeout: Duration,
    op: &str,
) -> ProtocolResult<StreamCollectOutcome<T>>
where
    S: futures::Stream<Item = Result<T, E>>,
    E: std::fmt::Display,
{
    use futures::StreamExt;
    let deadline = tokio::time::Instant::now() + total_timeout;
    let mut stream = std::pin::pin!(stream);
    let mut items = Vec::new();
    loop {
        let now = tokio::time::Instant::now();
        if now >= deadline {
            return Err(ProtocolError::Timeout(format!(
                "{op} exceeded overall timeout of {:.1}s after {} item(s)",
                total_timeout.as_secs_f64(),
                items.len()
            )));
        }
        let step_timeout = item_timeout.min(deadline.saturating_duration_since(now));
        match tokio::time::timeout(step_timeout, stream.next()).await {
            Ok(Some(Ok(entry))) => items.push(entry),
            Ok(Some(Err(err))) => {
                return Ok(StreamCollectOutcome::StreamError(err.to_string()));
            }
            Ok(None) => return Ok(StreamCollectOutcome::Complete(items)),
            Err(_) => {
                let hit_overall = tokio::time::Instant::now() >= deadline;
                return Err(ProtocolError::Timeout(if hit_overall {
                    format!(
                        "{op} exceeded overall timeout of {:.1}s after {} item(s)",
                        total_timeout.as_secs_f64(),
                        items.len()
                    )
                } else {
                    format!(
                        "{op} stalled waiting for next item for {:.1}s after {} item(s)",
                        item_timeout.as_secs_f64(),
                        items.len()
                    )
                }));
            }
        }
    }
}

/// Active RSD tunnel backing either a userspace `AdapterHandle` (USB/Wi-Fi) or `tunneld` IP.
#[derive(Clone)]
pub enum TunnelTransport {
    Adapter(AdapterHandle),
    TunneldIp(IpAddr),
}

impl TunnelTransport {
    pub async fn connect_service<T>(&mut self, handshake: &mut RsdHandshake) -> ProtocolResult<T>
    where
        T: RsdService + 'static,
    {
        self.connect_service_with_timeout(handshake, Duration::from_secs(DEFAULT_IO_TIMEOUT_SECS))
            .await
    }

    pub async fn connect_service_with_timeout<T>(
        &mut self,
        handshake: &mut RsdHandshake,
        timeout: Duration,
    ) -> ProtocolResult<T>
    where
        T: RsdService + 'static,
    {
        let svc_name = T::rsd_service_name();
        let port = handshake
            .services
            .get(svc_name.as_ref())
            .ok_or_else(|| ProtocolError::Service {
                service: svc_name.to_string(),
                message: "service not advertised in RSD handshake".to_string(),
            })?
            .port;
        with_io_timeout(timeout, &format!("connect_service({svc_name})"), async {
            let stream = self.connect_port_inner(port).await?;
            let fut: std::pin::Pin<
                Box<dyn std::future::Future<Output = Result<T, idevice::IdeviceError>> + Send>,
            > = Box::pin(T::from_stream(stream));
            fut.await.map_err(ProtocolError::Idevice)
        })
        .await
    }

    pub async fn connect_port(
        &mut self,
        port: u16,
    ) -> ProtocolResult<Box<dyn idevice::ReadWrite + 'static>> {
        self.connect_port_with_timeout(port, Duration::from_secs(DEFAULT_IO_TIMEOUT_SECS))
            .await
    }

    pub async fn connect_port_with_timeout(
        &mut self,
        port: u16,
        timeout: Duration,
    ) -> ProtocolResult<Box<dyn idevice::ReadWrite + 'static>> {
        with_io_timeout(
            timeout,
            &format!("connect_port({port})"),
            self.connect_port_inner(port),
        )
        .await
    }

    async fn connect_port_inner(
        &mut self,
        port: u16,
    ) -> ProtocolResult<Box<dyn idevice::ReadWrite + 'static>> {
        match self {
            Self::Adapter(handle) => handle
                .connect_to_service_port(port)
                .await
                .map_err(ProtocolError::Idevice),
            Self::TunneldIp(ip) => ip
                .connect_to_service_port(port)
                .await
                .map_err(ProtocolError::Idevice),
        }
    }
}

/// Discover all iOS devices visible over USB (`usbmuxd`), `tunneld`, saved Wi-Fi endpoints,
/// and cached RemotePairing records.
pub async fn discover_devices(tunneld_addr: Option<&str>) -> Vec<DiscoveredDevice> {
    discover_devices_with_options(tunneld_addr, false).await.0
}

/// Discover iOS devices across USB (`usbmuxd`), `tunneld`, saved Wi-Fi endpoints, and optionally
/// live LAN multicast mDNS (`_apple-mobdev2._tcp.local.` & `_remotepairing._tcp.local.`).
pub async fn discover_devices_with_options(
    tunneld_addr: Option<&str>,
    include_mdns: bool,
) -> (Vec<DiscoveredDevice>, Vec<DiscoveredWifiService>) {
    let mut devices = Vec::new();
    let mut seen_udids = std::collections::HashSet::new();

    // 1. USB via usbmuxd (bounded timeouts so a stalled usbmuxd never freezes discovery)
    if let Ok(Ok(mut mux)) =
        tokio::time::timeout(Duration::from_secs(3), crate::muxd::connection()).await
    {
        if let Ok(Ok(usb_devs)) =
            tokio::time::timeout(Duration::from_secs(3), mux.get_devices()).await
        {
            for dev in usb_devs {
                let conn_type = match dev.connection_type {
                    UsbmuxConnection::Usb => "USB",
                    UsbmuxConnection::Network(_) => "Network",
                    UsbmuxConnection::Unknown(_) => "Unknown",
                };
                let is_usb = matches!(dev.connection_type, UsbmuxConnection::Usb);
                let paired = matches!(
                    tokio::time::timeout(Duration::from_secs(2), mux.get_pair_record(&dev.udid))
                        .await,
                    Ok(Ok(_))
                );
                let mut name = None;
                let mut product_type = None;
                let mut ios_version = None;

                if is_usb {
                    let provider = dev.to_provider(crate::muxd::addr().await, CLIENT_LABEL);
                    let _ = tokio::time::timeout(Duration::from_secs(3), async {
                        if let Ok(mut lc) = LockdownClient::connect(&provider).await {
                            if let Ok(v) = lc.get_value(Some("DeviceName"), None).await {
                                name = v.as_string().map(ToString::to_string);
                            }
                            if let Ok(v) = lc.get_value(Some("ProductType"), None).await {
                                product_type = v.as_string().map(ToString::to_string);
                            }
                            if let Ok(v) = lc.get_value(Some("ProductVersion"), None).await {
                                ios_version = v.as_string().map(ToString::to_string);
                            }
                        }
                    })
                    .await;
                }

                seen_udids.insert(dev.udid.clone());
                devices.push(DiscoveredDevice {
                    udid: dev.udid,
                    connection_type: conn_type.to_string(),
                    transport: if is_usb {
                        crate::types::TransportKind::Usb
                    } else {
                        crate::types::TransportKind::Wifi
                    },
                    name,
                    product_type,
                    ios_version,
                    address: None,
                    port: None,
                    paired,
                });
            }
        }
    }

    // 2. tunneld (if running locally)
    let td_addr_str = tunneld_addr.unwrap_or(DEFAULT_TUNNELD_ADDR);
    if let Ok(sock_addr) = td_addr_str.parse::<SocketAddr>() {
        if let Ok(Ok(td_map)) = tokio::time::timeout(
            Duration::from_millis(800),
            idevice::tunneld::get_tunneld_devices(sock_addr),
        )
        .await
        {
            for (udid, td) in td_map {
                if seen_udids.insert(udid.clone()) {
                    devices.push(DiscoveredDevice {
                        udid,
                        connection_type: "tunneld".to_string(),
                        transport: crate::types::TransportKind::Tunneld,
                        name: None,
                        product_type: None,
                        ios_version: None,
                        address: Some(td.tunnel_address),
                        port: Some(td.tunnel_port),
                        paired: true,
                    });
                }
            }
        }
    }

    // 3. Saved Wi-Fi endpoints & cached remote pairings
    let cached_pairings: HashMap<String, _> =
        discover_cached_remote_pairings().into_iter().collect();
    for ep in list_saved_wifi_endpoints() {
        if seen_udids.insert(ep.udid.clone()) {
            devices.push(DiscoveredDevice {
                udid: ep.udid.clone(),
                connection_type: "Wi-Fi (saved)".to_string(),
                transport: crate::types::TransportKind::Wifi,
                name: ep.name,
                product_type: None,
                ios_version: None,
                address: Some(ep.ip),
                port: Some(ep.port),
                paired: cached_pairings.contains_key(&ep.udid),
            });
        }
    }

    // 4. Optional pure-Rust UDP mDNS discovery (`_apple-mobdev2._tcp` & `_remotepairing._tcp`)
    let mdns_services = if include_mdns {
        let found = probe_ios_wifi_mdns(Duration::from_millis(750)).await;
        for svc in &found {
            let addr = svc
                .ipv4_addrs
                .first()
                .map(ToString::to_string)
                .or_else(|| svc.ipv6_addrs.first().map(ToString::to_string));
            let Some(ip_str) = addr else {
                continue;
            };
            let id_key = svc
                .device_id
                .clone()
                .or_else(|| svc.mac_address.clone())
                .unwrap_or_else(|| svc.instance_name.clone());
            if seen_udids.insert(id_key.clone()) {
                devices.push(DiscoveredDevice {
                    udid: id_key.clone(),
                    connection_type: "Wi-Fi (mDNS)".to_string(),
                    transport: crate::types::TransportKind::Wifi,
                    name: svc.host_target.clone(),
                    product_type: None,
                    ios_version: None,
                    address: Some(ip_str),
                    port: svc.port.or(Some(DEFAULT_WIFI_PAIRING_PORT)),
                    paired: cached_pairings.contains_key(&id_key),
                });
            }
        }
        found
    } else {
        Vec::new()
    };

    (devices, mdns_services)
}

/// Dedicated CoreDevice `PasteboardServiceClient` read-only (`PULL`) channel of [`PasteboardPool`].
struct RsdPasteboardReader {
    client: Mutex<PasteboardServiceClient<Box<dyn idevice::ReadWrite + 'static>>>,
    io_timeout: Duration,
}

#[async_trait::async_trait]
impl PasteboardReader for RsdPasteboardReader {
    async fn pull_text(&self) -> ProtocolResult<Option<String>> {
        let snap = self
            .pull_snapshot(DataInclusionPolicy::PromiseSecondary)
            .await?;
        Ok(snap.text())
    }

    async fn pull_snapshot(
        &self,
        policy: DataInclusionPolicy,
    ) -> ProtocolResult<PasteboardSnapshot> {
        let mut guard = self.client.lock().await;
        tokio::time::timeout(
            self.io_timeout.min(Duration::from_millis(3_000)),
            guard.get_with_policy(GENERAL_PASTEBOARD, policy),
        )
        .await
        .map_err(|_| ProtocolError::Timeout("pasteboard pull_snapshot timed out".into()))?
        .map_err(ProtocolError::Idevice)
    }
}

/// Dedicated CoreDevice `RemoteXpcClient` write-only (`SET`) channel of [`PasteboardPool`]
/// supporting multi-item UTI writes and local-only [`PasteboardSourceMetadata`] stamping.
struct RsdPasteboardWriter {
    xpc: Mutex<RemoteXpcClient<Box<dyn idevice::ReadWrite + 'static>>>,
    io_timeout: Duration,
}

#[async_trait::async_trait]
impl PasteboardWriter for RsdPasteboardWriter {
    async fn set_text(&self, text: &str) -> ProtocolResult<()> {
        let meta = PasteboardSourceMetadata::local_only(uuid::Uuid::new_v4().to_string(), 1);
        self.set_text_with_metadata(text, &meta).await
    }

    async fn set_text_with_metadata(
        &self,
        text: &str,
        metadata: &PasteboardSourceMetadata,
    ) -> ProtocolResult<()> {
        let item = PasteboardWriteItem::from_text(text);
        self.set_items(&[item], metadata).await
    }

    async fn set_items(
        &self,
        items: &[PasteboardWriteItem],
        metadata: &PasteboardSourceMetadata,
    ) -> ProtocolResult<()> {
        let msg = build_set_pasteboard_xpc(GENERAL_PASTEBOARD, items, metadata);
        let mut guard = self.xpc.lock().await;
        tokio::time::timeout(self.io_timeout, async {
            guard.send_object(msg, true).await?;
            // Drain the SET_REPLY acknowledgement.
            let _ = guard.recv().await?;
            Ok::<(), idevice::IdeviceError>(())
        })
        .await
        .map_err(|_| {
            ProtocolError::Timeout(format!(
                "pasteboard set_items timed out after {:.1}s",
                self.io_timeout.as_secs_f64()
            ))
        })?
        .map_err(ProtocolError::Idevice)
    }
}

enum LocationSimCommand {
    Set {
        latitude: f64,
        longitude: f64,
        reply: oneshot::Sender<ProtocolResult<()>>,
    },
    Clear {
        reply: oneshot::Sender<ProtocolResult<()>>,
    },
}

/// Persistent DVT `LocationSimulation` session actor keeping the DTX connection alive so iOS
/// retains simulated GPS coordinates until explicitly cleared or the session drops.
struct ActiveLocationSimulation {
    tx: mpsc::Sender<LocationSimCommand>,
    task: tokio::task::JoinHandle<()>,
}

impl Drop for ActiveLocationSimulation {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// Detailed outcome returned by [`ProtocolSession::hid_type_text_detailed`], surfacing any
/// non-fatal clipboard restore/clear warning so restore failures are never hidden silently.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HidTypeTextOutcome {
    pub method_used: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clipboard_restore_warning: Option<String>,
}

/// TTL for cached PID -> bundle_id hits (60 s).
const PROCESS_BUNDLE_HIT_TTL: Duration = Duration::from_secs(60);
/// TTL for cached PID -> bundle_id misses (10 s).
const PROCESS_BUNDLE_MISS_TTL: Duration = Duration::from_secs(10);
/// Bounded lookup cap for `list_processes` during AX `bundle_id` enrichment (2 s).
const PROCESS_BUNDLE_RESOLVE_TIMEOUT: Duration = Duration::from_secs(2);

/// Per-session cache mapping running PIDs to iOS bundle identifiers via installed app
/// path-prefix matching (60 s hit TTL, 10 s miss TTL).
#[derive(Debug, Default)]
struct ProcessBundleCache {
    by_pid: HashMap<u32, (Option<String>, std::time::Instant)>,
    app_paths: Option<(Vec<(String, String)>, std::time::Instant)>,
}

impl ProcessBundleCache {
    fn get_pid(&self, pid: u32, now: std::time::Instant) -> Option<Option<&str>> {
        let (val, at) = self.by_pid.get(&pid)?;
        let ttl = if val.is_some() {
            PROCESS_BUNDLE_HIT_TTL
        } else {
            PROCESS_BUNDLE_MISS_TTL
        };
        if now.saturating_duration_since(*at) <= ttl {
            Some(val.as_deref())
        } else {
            None
        }
    }

    fn insert_pid(&mut self, pid: u32, bundle_id: Option<String>, now: std::time::Instant) {
        self.by_pid.insert(pid, (bundle_id, now));
    }

    fn get_app_paths(&self, now: std::time::Instant) -> Option<&[(String, String)]> {
        let (paths, at) = self.app_paths.as_ref()?;
        if now.saturating_duration_since(*at) <= PROCESS_BUNDLE_HIT_TTL {
            Some(paths.as_slice())
        } else {
            None
        }
    }

    fn set_app_paths(&mut self, paths: Vec<(String, String)>, now: std::time::Instant) {
        self.app_paths = Some((paths, now));
    }
}

/// Normalize an iOS bundle or executable path for reliable prefix matching across
/// `file://` URLs and `/private/var/...` vs `/var/...` aliases.
fn normalize_ios_app_path(path: &str) -> String {
    let trimmed = path.trim();
    let without_scheme = trimmed.strip_prefix("file://").unwrap_or(trimmed);
    let without_private = without_scheme
        .strip_prefix("/private")
        .filter(|rest| rest.starts_with('/'))
        .unwrap_or(without_scheme);
    without_private.trim_end_matches('/').to_ascii_lowercase()
}

/// Returns `true` if a running process executable path belongs to `bundle_id`, preferring
/// exact installed `.app` bundle paths from `stream_apps` and falling back to `<leaf>.app`
/// only when no installed bundle paths are known for `bundle_id`.
fn process_exe_matches_bundle(
    exe_path: &str,
    bundle_id: &str,
    installed_bundle_paths: &[String],
) -> bool {
    let norm_exe = normalize_ios_app_path(exe_path);
    if norm_exe.is_empty() {
        return false;
    }
    if !installed_bundle_paths.is_empty() {
        return installed_bundle_paths.iter().any(|raw_path| {
            let norm_app = normalize_ios_app_path(raw_path);
            !norm_app.is_empty()
                && (norm_exe == norm_app
                    || norm_exe
                        .strip_prefix(norm_app.as_str())
                        .is_some_and(|rest| rest.starts_with('/')))
        });
    }
    let app_leaf = format!("{}.app", bundle_id.rsplit('.').next().unwrap_or(bundle_id));
    let app_leaf_lower = app_leaf.to_ascii_lowercase();
    let bundle_lower = bundle_id.to_ascii_lowercase();
    norm_exe.contains(&format!("/{app_leaf_lower}/"))
        || norm_exe.ends_with(&format!("/{app_leaf_lower}"))
        || norm_exe == app_leaf_lower
        || norm_exe.contains(&bundle_lower)
}

/// Resolve an executable path against `(app_bundle_path, bundle_id)` entries using the
/// deepest (longest) matching path prefix.
fn resolve_bundle_id_from_exe_path(
    exe_path: &str,
    app_paths: &[(String, String)],
) -> Option<String> {
    let trimmed = exe_path.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.contains("/SpringBoard.app/") || trimmed.ends_with("/SpringBoard") {
        return Some("com.apple.springboard".to_owned());
    }
    let norm_exe = normalize_ios_app_path(trimmed);
    app_paths
        .iter()
        .filter_map(|(prefix, bundle_id)| {
            let norm_prefix = normalize_ios_app_path(prefix);
            if norm_prefix.is_empty() {
                return None;
            }
            let matched = norm_exe == norm_prefix
                || norm_exe
                    .strip_prefix(norm_prefix.as_str())
                    .is_some_and(|rest| rest.starts_with('/'));
            matched.then_some((norm_prefix.len(), bundle_id))
        })
        .max_by_key(|(len, _)| *len)
        .map(|(_, bundle_id)| bundle_id.clone())
}

/// Extract active/primary display `(displayId, uniqueId)` from a CoreDevice `getdisplayinfo`
/// JSON response (supports foldable/multi-display iOS devices such as `iPhone Duo`).
pub(crate) fn parse_active_display_ids(
    display_info: &serde_json::Value,
) -> (Option<i64>, Option<String>) {
    let Some(displays) = display_info.get("displays").and_then(|v| v.as_array()) else {
        return (None, None);
    };
    if displays.is_empty() {
        return (None, None);
    }
    let chosen = displays
        .iter()
        .find(|d| d.get("active").and_then(|v| v.as_bool()) == Some(true))
        .or_else(|| {
            displays
                .iter()
                .find(|d| d.get("primary").and_then(|v| v.as_bool()) == Some(true))
        })
        .unwrap_or(&displays[0]);
    let display_id = chosen
        .get("displayId")
        .or_else(|| chosen.get("displayID"))
        .or_else(|| chosen.get("id"))
        .and_then(|v| {
            v.as_i64()
                .or_else(|| v.as_u64().and_then(|u| i64::try_from(u).ok()))
        })
        .filter(|&id| id > 0);
    let unique_id = chosen
        .get("uniqueId")
        .or_else(|| chosen.get("uniqueID"))
        .or_else(|| chosen.get("displayUniqueID"))
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    (display_id, unique_id)
}

/// Returns `true` only when a RemotePairing error explicitly indicates that the device rejected
/// our saved pairing credentials (`PairVerifyFailed` / invalid credentials), as opposed to a
/// transient network, USB, or VPN timeout that must NOT overwrite the cached `RpPairingFile`.
pub fn is_pair_verify_failed_error(err_msg: &str) -> bool {
    let lower = err_msg.to_ascii_lowercase();
    lower.contains("pairverifyfailed")
        || lower.contains("pair verify failed")
        || lower.contains("pair-verify failed")
        || lower.contains("pair_verify_failed")
        || lower.contains("invalid pairing")
        || lower.contains("pairing rejected")
        || lower.contains("kerrpairverify")
        || lower.contains("unpaired")
        || (lower.contains("authentication") && lower.contains("failed"))
}

/// Active protocol session bound to one physical iOS device.
pub struct ProtocolSession {
    pub udid: String,
    pub transport_kind: crate::types::TransportKind,
    handshake: RsdHandshake,
    tunnel: TunnelTransport,
    usb_provider: Option<UsbmuxdProvider>,
    ax_conn: Option<RemoteAxConnection>,
    syslog: SyslogHandle,
    hid_gate: Option<HidAuthGate>,
    recording: Option<ActiveRecording>,
    hid_client: Option<UniversalHidServiceClient<Box<dyn idevice::ReadWrite + 'static>>>,
    indigo_hid_client: Option<IndigoHidClient<Box<dyn idevice::ReadWrite + 'static>>>,
    app_service_client: Option<AppServiceClient<Box<dyn idevice::ReadWrite + 'static>>>,
    device_info_client: Option<CoreDeviceServiceClient<Box<dyn idevice::ReadWrite + 'static>>>,
    touch_primed: bool,
    active_touch_contacts: Option<ActiveTouchContacts>,
    active_display_id: Option<i64>,
    active_display_unique_id: Option<String>,
    screen_capture_client:
        Option<ScreenCaptureServiceClient<Box<dyn idevice::ReadWrite + 'static>>>,
    screencapture_jpeg_unsupported: bool,
    getlockstate_unsupported: bool,
    ax_breaker: AxCircuitBreakerState,
    last_backlight_probe: Option<(std::time::Instant, DisplayAodState)>,
    pasteboard_pool: Option<PasteboardPool<RsdPasteboardReader, RsdPasteboardWriter>>,
    last_clipboard_restore_warning: Option<String>,
    darwin_push: DarwinPushEngine,
    push_task: Option<tokio::task::JoinHandle<()>>,
    push_epoch: Arc<AtomicU64>,
    ax_invalidation_epoch: Arc<AtomicU64>,
    last_seen_ax_invalidation_epoch: u64,
    cached_lock: Option<CachedLockClassification>,
    process_bundle_cache: ProcessBundleCache,
    supervisor: Arc<ConnectionSupervisor>,
    supervisor_generation: u64,
    invalidated_generation: Arc<AtomicU64>,
    last_applied_invalidation_generation: u64,
    heartbeat_monitor: Option<LiveHeartbeatMonitor>,
    location_sim: Option<ActiveLocationSimulation>,
    geometry_fence: GestureGeometryFence,
    warmup_policy: HidWarmupPolicy,
    connected_wifi_port: Option<u16>,
    io_timeout: Duration,
}

/// Derive a deterministic UUIDv3 host identifier for RSD handshakes from the local host name
/// and a per-device/tunnel seed so reconnects do not accumulate stale RemoteXPC peer records.
pub fn deterministic_rsd_host_uuid(seed: &str) -> uuid::Uuid {
    let host = system_hostname_for_pairing();
    let normalized_seed = seed.trim().to_ascii_lowercase();
    let material = format!("agent-iphone-rsd:{host}:{normalized_seed}");
    uuid::Uuid::new_v3(&uuid::Uuid::NAMESPACE_DNS, material.as_bytes())
}

fn rsd_handshake_lock_for_tunnel(tunnel_key: &str) -> Arc<Mutex<()>> {
    static LOCKS: OnceLock<std::sync::Mutex<HashMap<String, Arc<Mutex<()>>>>> = OnceLock::new();
    let key = tunnel_key.trim().to_ascii_lowercase();
    let map = LOCKS.get_or_init(|| std::sync::Mutex::new(HashMap::new()));
    let mut guard = map
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    Arc::clone(guard.entry(key).or_insert_with(|| Arc::new(Mutex::new(()))))
}

async fn perform_serialized_rsd_handshake(
    tunnel_key: &str,
    socket: impl idevice::ReadWrite,
    host_uuid: uuid::Uuid,
) -> ProtocolResult<RsdHandshake> {
    let gate = rsd_handshake_lock_for_tunnel(tunnel_key);
    let _guard = gate.lock().await;

    const REMOTE_XPC_VERSION_FLAGS: u64 = 0x0100_0000_0000_0006;
    let mut xpc_client = RemoteXpcClient::new(socket).await?;
    xpc_client.do_handshake().await?;

    let mut props = xpc::Dictionary::new();
    props.insert(
        "RemoteXPCVersionFlags".to_owned(),
        xpc::XPCObject::UInt64(REMOTE_XPC_VERSION_FLAGS),
    );
    props.insert(
        "SensitivePropertiesVisible".to_owned(),
        xpc::XPCObject::Bool(true),
    );

    let mut msg = xpc::Dictionary::new();
    msg.insert(
        "MessageType".to_owned(),
        xpc::XPCObject::String("Handshake".to_owned()),
    );
    msg.insert(
        "MessagingProtocolVersion".to_owned(),
        xpc::XPCObject::UInt64(7),
    );
    msg.insert("UUID".to_owned(), xpc::XPCObject::Uuid(host_uuid));
    msg.insert("Properties".to_owned(), xpc::XPCObject::Dictionary(props));
    msg.insert(
        "Services".to_owned(),
        xpc::XPCObject::Dictionary(xpc::Dictionary::new()),
    );
    xpc_client
        .send_object(xpc::XPCObject::Dictionary(msg), false)
        .await?;
    let data = xpc_client.recv_root().await?;

    let services_dict = data
        .as_dictionary()
        .and_then(|x| x.get("Services"))
        .and_then(|x| x.as_dictionary())
        .ok_or_else(|| {
            ProtocolError::Idevice(idevice::IdeviceError::UnexpectedResponse(
                "missing Services dictionary in RSD handshake".into(),
            ))
        })?;

    let mut services: HashMap<String, idevice::rsd::RsdService> = HashMap::new();
    for (name, service) in services_dict {
        let Some(service_dict) = service.as_dictionary() else {
            continue;
        };
        let Some(entitlement) = service_dict.get("Entitlement").and_then(|x| x.as_string()) else {
            continue;
        };
        let Some(port) = service_dict
            .get("Port")
            .and_then(|x| x.as_string())
            .and_then(|x| x.parse::<u16>().ok())
        else {
            continue;
        };
        let svc_props = service_dict
            .get("Properties")
            .and_then(|x| x.as_dictionary());
        let uses_remote_xpc = svc_props
            .and_then(|p| p.get("UsesRemoteXPC"))
            .and_then(|x| x.as_boolean())
            .unwrap_or(false);
        let features = svc_props
            .and_then(|p| p.get("Features"))
            .and_then(|x| x.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_string().map(ToString::to_string))
                    .collect::<Vec<String>>()
            });
        let service_version = svc_props
            .and_then(|p| p.get("ServiceVersion"))
            .and_then(|x| x.as_signed_integer());

        services.insert(
            name.clone(),
            idevice::rsd::RsdService {
                entitlement: entitlement.to_owned(),
                port,
                uses_remote_xpc,
                features,
                service_version,
            },
        );
    }

    let protocol_version = data
        .as_dictionary()
        .and_then(|x| x.get("MessagingProtocolVersion"))
        .and_then(|x| x.as_signed_integer())
        .ok_or_else(|| {
            ProtocolError::Idevice(idevice::IdeviceError::UnexpectedResponse(
                "missing MessagingProtocolVersion in RSD handshake".into(),
            ))
        })? as usize;

    let uuid = data
        .as_dictionary()
        .and_then(|x| x.get("UUID"))
        .and_then(|x| x.as_string())
        .ok_or_else(|| {
            ProtocolError::Idevice(idevice::IdeviceError::UnexpectedResponse(
                "missing UUID in RSD handshake".into(),
            ))
        })?
        .to_owned();

    let properties = data
        .as_dictionary()
        .and_then(|x| x.get("Properties"))
        .and_then(|x| x.as_dictionary())
        .ok_or_else(|| {
            ProtocolError::Idevice(idevice::IdeviceError::UnexpectedResponse(
                "missing Properties dictionary in RSD handshake".into(),
            ))
        })?
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect::<HashMap<String, plist::Value>>();

    Ok(RsdHandshake {
        services,
        protocol_version,
        properties,
        uuid,
    })
}

/// Split an inline `host:port` or bracketed IPv6 `[addr]:port` string into `(clean_host, Option<u16>)`.
pub fn split_wifi_host_and_port(raw: &str) -> (String, Option<u16>) {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix('[')
        && let Some(end_bracket) = rest.find(']')
    {
        let host = rest[..end_bracket].trim().to_owned();
        let after = rest[end_bracket + 1..].trim();
        if let Some(port_str) = after.strip_prefix(':')
            && let Ok(port) = port_str.parse::<u16>()
            && port > 0
        {
            return (host, Some(port));
        }
        return (host, None);
    }
    // Unbracketed IPv6 literal (contains 2+ colons): never split on `:`.
    if trimmed.matches(':').count() == 1
        && let Some((host, port_str)) = trimmed.rsplit_once(':')
        && !host.trim().is_empty()
        && let Ok(port) = port_str.trim().parse::<u16>()
        && port > 0
    {
        return (host.trim().to_owned(), Some(port));
    }
    (trimmed.to_owned(), None)
}

fn is_connection_refused_message(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    lower.contains("connection refused")
        || lower.contains("os error 111")
        || lower.contains("os error 61")
        || lower.contains("os error 10061")
        || lower.contains("econnrefused")
}

fn is_connection_refused_error(err: &ProtocolError) -> bool {
    is_connection_refused_message(&err.to_string())
}

fn is_connection_refused_or_timed_out_message(msg: &str, timed_out: bool) -> bool {
    if timed_out || is_connection_refused_message(msg) {
        return true;
    }
    let lower = msg.to_ascii_lowercase();
    lower.contains("timed out")
        || lower.contains("timeout")
        || lower.contains("os error 110")
        || lower.contains("etimedout")
}

impl Drop for ProtocolSession {
    fn drop(&mut self) {
        self.stop_darwin_push_listener();
        self.heartbeat_monitor = None;
        self.location_sim = None;
    }
}

/// Resolve the effective transport mode for [`ProtocolSession::connect`].
///
/// Honors explicit `config.transport` (`"usb"`, `"wifi"`, `"tunneld"`). When `transport` is
/// omitted or `"auto"` and an explicit `config.wifi_host` is provided, selects `"wifi"` so
/// `--wifi-host` never silently attaches to a USB-connected device instead.
pub fn effective_transport_mode(config: &ConnectionConfig) -> String {
    let raw = config
        .transport
        .as_deref()
        .unwrap_or("auto")
        .trim()
        .to_ascii_lowercase();
    match raw.as_str() {
        "usb" | "wifi" | "tunneld" => raw,
        _ => {
            let has_tailnet = config
                .tailnet_ip
                .as_deref()
                .is_some_and(|h| !h.trim().is_empty())
                || std::env::var(TAILNET_IP_ENV)
                    .ok()
                    .is_some_and(|h| !h.trim().is_empty());
            if has_tailnet
                || config
                    .wifi_host
                    .as_deref()
                    .is_some_and(|h| !h.trim().is_empty())
            {
                "wifi".to_string()
            } else {
                "auto".to_string()
            }
        }
    }
}

/// Returns `true` only when `open_pcapd_client` failed because iOS prohibits `pcapd` over
/// untethered Wi-Fi RSD (`ServiceProhibited` / RSD service unavailable), avoiding accidental
/// fallback on unrelated transport/auth/timeout errors.
pub fn is_pcapd_service_prohibited(err: &ProtocolError) -> bool {
    let msg = err.to_string().to_ascii_lowercase();
    msg.contains("serviceprohibited")
        || msg.contains("service prohibited")
        || msg.contains("service_prohibited")
        || (msg.contains("com.apple.pcapd")
            && (msg.contains("not found")
                || msg.contains("unavailable")
                || msg.contains("prohibited")))
}

impl ProtocolSession {
    fn from_established(
        udid: String,
        transport_kind: crate::types::TransportKind,
        handshake: RsdHandshake,
        tunnel: TunnelTransport,
        usb_provider: Option<UsbmuxdProvider>,
        io_timeout: Duration,
    ) -> Self {
        let invalidated_generation = Arc::new(AtomicU64::new(0));
        let connector = Arc::new(SessionInvalidationConnector::new(Arc::clone(
            &invalidated_generation,
        )));
        let cache = shared_endpoint_cache();
        let supervisor = Arc::new(ConnectionSupervisor::new(
            connector,
            cache,
            SupervisorConfig::default(),
        ));
        Self {
            udid,
            transport_kind,
            handshake,
            tunnel,
            usb_provider,
            ax_conn: None,
            syslog: SyslogHandle::default(),
            hid_gate: None,
            recording: None,
            hid_client: None,
            indigo_hid_client: None,
            app_service_client: None,
            device_info_client: None,
            touch_primed: false,
            active_touch_contacts: None,
            active_display_id: None,
            active_display_unique_id: None,
            screen_capture_client: None,
            screencapture_jpeg_unsupported: false,
            getlockstate_unsupported: false,
            ax_breaker: AxCircuitBreakerState::default(),
            last_backlight_probe: None,
            pasteboard_pool: None,
            last_clipboard_restore_warning: None,
            darwin_push: DarwinPushEngine::new(),
            push_task: None,
            push_epoch: Arc::new(AtomicU64::new(0)),
            ax_invalidation_epoch: Arc::new(AtomicU64::new(0)),
            last_seen_ax_invalidation_epoch: 0,
            cached_lock: None,
            process_bundle_cache: ProcessBundleCache::default(),
            supervisor,
            supervisor_generation: 0,
            invalidated_generation,
            last_applied_invalidation_generation: 0,
            heartbeat_monitor: None,
            location_sim: None,
            geometry_fence: GestureGeometryFence::new(),
            warmup_policy: HidWarmupPolicy::default(),
            connected_wifi_port: None,
            io_timeout,
        }
    }

    /// Configured per-RPC I/O timeout for this session.
    pub const fn io_timeout(&self) -> Duration {
        self.io_timeout
    }

    /// Actual RemotePairing TCP port used to establish this Wi-Fi session, if applicable.
    pub const fn connected_wifi_port(&self) -> Option<u16> {
        self.connected_wifi_port
    }

    /// Current live [`HeartbeatState`] tracked by the wired [`ConnectionSupervisor`].
    pub fn heartbeat_state(&self) -> HeartbeatState {
        self.heartbeat_monitor
            .as_ref()
            .map_or(HeartbeatState::Inactive, LiveHeartbeatMonitor::state)
    }

    /// Reference to this session's wired [`ConnectionSupervisor`].
    pub fn connection_supervisor(&self) -> &Arc<ConnectionSupervisor> {
        &self.supervisor
    }

    /// Cached active display numeric ID (`displayId` from `getdisplayinfo`, falling back to `1`).
    pub fn active_display_id(&self) -> Option<i64> {
        self.active_display_id
    }

    /// Cached active display `uniqueId` UUID string (e.g. for foldable `iPhone Duo` routing).
    pub fn active_display_unique_id(&self) -> Option<&str> {
        self.active_display_unique_id.as_deref()
    }

    /// CoreDevice 699.2 push/motion capabilities advertised in this session's RSD handshake.
    pub fn coredevice_push_capabilities(&self) -> CoreDevicePushCapabilities {
        CoreDevicePushCapabilities::from_advertised_names(
            self.handshake.services.keys().map(String::as_str),
        )
    }

    fn resolved_display_id(&self) -> i64 {
        self.active_display_id.unwrap_or(1)
    }

    fn update_active_display_from_json(&mut self, disp_json: &serde_json::Value) {
        let (display_id, unique_id) = parse_active_display_ids(disp_json);
        if display_id.is_some() {
            self.active_display_id = display_id;
        }
        if unique_id.is_some() {
            self.active_display_unique_id = unique_id;
        }
    }

    fn sync_supervisor_invalidation(&mut self) {
        let invalidated = self.invalidated_generation.load(Ordering::Acquire);
        if self.supervisor_generation > 0
            && invalidated >= self.supervisor_generation
            && invalidated > self.last_applied_invalidation_generation
        {
            self.last_applied_invalidation_generation = invalidated;
            self.reset_hid_client();
            self.indigo_hid_client = None;
            self.app_service_client = None;
            self.device_info_client = None;
            self.screen_capture_client = None;
            self.pasteboard_pool = None;
            self.ax_conn = None;
            self.cached_lock = None;
        }
    }

    async fn start_supervisor_and_heartbeat(&mut self, scoped_endpoint: Option<ScopedEndpoint>) {
        let route = match self.transport_kind {
            crate::types::TransportKind::Usb | crate::types::TransportKind::Mock => {
                RouteCandidate::usb(&self.udid)
            }
            crate::types::TransportKind::Wifi | crate::types::TransportKind::Tunneld => {
                if let Some(ep) = scoped_endpoint {
                    RouteCandidate::direct_wifi(&self.udid, RouteSource::Cached, ep)
                } else {
                    RouteCandidate::usb(&self.udid)
                }
            }
        };
        let supervised = self
            .supervisor
            .register_external_session(&self.udid, route)
            .await;
        self.supervisor_generation = supervised.generation;

        let hb_timeout = self.io_timeout.min(Duration::from_secs(3));
        // Only spawn lockdownd `HeartbeatClient` over USB (`usb_provider`). Over Wi-Fi/Tailscale
        // RemotePairing tunnels, `com.apple.mobile.heartbeat.shim.remote` drops immediately with
        // `device socket io failed` on iOS/iPadOS 27.2.1, which would falsely mark a healthy
        // Wi-Fi CDTunnel invalidated.
        let hb_client = if let Some(ref provider) = self.usb_provider {
            match tokio::time::timeout(hb_timeout, HeartbeatClient::connect(provider)).await {
                Ok(Ok(client)) => Some(client),
                Ok(Err(err)) => {
                    debug!("USB HeartbeatClient connect skipped ({err})");
                    None
                }
                Err(_) => None,
            }
        } else {
            None
        };

        if let Some(client) = hb_client {
            self.heartbeat_monitor = Some(LiveHeartbeatMonitor::spawn(
                client,
                Arc::clone(&self.supervisor),
                self.udid.clone(),
                self.supervisor_generation,
            ));
        }
    }

    /// Connect automatically: honors explicit `config.transport` (`usb`, `wifi`, `tunneld`),
    /// prefers Wi-Fi directly when `config.wifi_host` or `config.tailnet_ip` is explicitly provided,
    /// otherwise tries USB first, then tunneld, then saved Wi-Fi endpoints.
    pub async fn connect(config: &ConnectionConfig) -> ProtocolResult<Self> {
        // Validate explicit `--tailnet-ip` up front so non-Tailscale IPs fail closed immediately.
        let _ = config.resolved_tailnet_target()?;
        let mode = effective_transport_mode(config);
        let timeout = config.effective_timeout();

        match mode.as_str() {
            "usb" => {
                Box::pin(Self::connect_usb_with_timeout(
                    config.udid.as_deref(),
                    timeout,
                ))
                .await
            }
            "tunneld" => {
                Box::pin(Self::connect_tunneld_with_timeout(
                    config.udid.as_deref(),
                    config.tunneld_addr.as_deref(),
                    timeout,
                ))
                .await
            }
            "wifi" => {
                let (ip, port) = resolve_wifi_target(config)?;
                let explicit_wifi_only = config
                    .transport
                    .as_deref()
                    .is_some_and(|t| t.trim().eq_ignore_ascii_case("wifi"));
                match Box::pin(Self::connect_wifi_with_timeout(
                    &ip,
                    port,
                    config.udid.as_deref(),
                    timeout,
                ))
                .await
                {
                    Ok(sess) => Ok(sess),
                    Err(wifi_err)
                        if !explicit_wifi_only && is_connection_refused_error(&wifi_err) =>
                    {
                        warn!(
                            "Wi-Fi RemotePairing to {ip}:{port} failed with ConnectionRefused in auto mode ({wifi_err}); falling back to USB"
                        );
                        if let Ok(mut usb_sess) = Box::pin(Self::connect_usb_with_timeout(
                            config.udid.as_deref(),
                            timeout.min(Duration::from_secs(10)),
                        ))
                        .await
                        {
                            usb_sess.io_timeout = timeout;
                            return Ok(usb_sess);
                        }
                        Err(wifi_err)
                    }
                    Err(wifi_err) => Err(wifi_err),
                }
            }
            _ => {
                // Auto: prefer USB (short bounded attempt so stalled usbmuxd doesn't block Wi-Fi)
                // -> tunneld -> Wi-Fi
                let usb_probe_timeout = timeout.min(Duration::from_secs(10));
                if let Ok(mut sess) = Box::pin(Self::connect_usb_with_timeout(
                    config.udid.as_deref(),
                    usb_probe_timeout,
                ))
                .await
                {
                    sess.io_timeout = timeout;
                    return Ok(sess);
                }
                if let Ok(mut sess) = Box::pin(Self::connect_tunneld_with_timeout(
                    config.udid.as_deref(),
                    config.tunneld_addr.as_deref(),
                    timeout.min(Duration::from_secs(5)),
                ))
                .await
                {
                    sess.io_timeout = timeout;
                    return Ok(sess);
                }
                if let Ok((ip, port)) = resolve_wifi_target(config) {
                    return Box::pin(Self::connect_wifi_with_timeout(
                        &ip,
                        port,
                        config.udid.as_deref(),
                        timeout,
                    ))
                    .await;
                }
                Err(ProtocolError::DeviceNotFound(
                    "No iPhone found over USB, tunneld, or saved Wi-Fi endpoints. Connect via USB or run `agent-iphone connect <ip>`."
                        .to_string(),
                ))
            }
        }
    }

    /// Connect over USB via `usbmuxd` -> `CoreDeviceProxy` -> userspace TCP tunnel -> `RsdHandshake`.
    pub async fn connect_usb(udid_filter: Option<&str>) -> ProtocolResult<Self> {
        Self::connect_usb_with_timeout(udid_filter, Duration::from_secs(DEFAULT_IO_TIMEOUT_SECS))
            .await
    }

    /// Connect over USB with an explicit I/O timeout.
    pub async fn connect_usb_with_timeout(
        udid_filter: Option<&str>,
        timeout: Duration,
    ) -> ProtocolResult<Self> {
        with_io_timeout(timeout, "connect_usb", async move {
            let mut mux = crate::muxd::connection()
                .await
                .map_err(|e| ProtocolError::Connection(format!("usbmuxd unavailable: {e}")))?;
            let devs = mux.get_devices().await?;
            let target = devs
                .into_iter()
                .filter(|d| matches!(d.connection_type, UsbmuxConnection::Usb))
                .find(|d| udid_filter.is_none_or(|u| d.udid.eq_ignore_ascii_case(u)))
                .ok_or_else(|| {
                    ProtocolError::DeviceNotFound(match udid_filter {
                        Some(u) => format!("USB device {u} not found"),
                        None => "No USB iOS device connected".to_string(),
                    })
                })?;

            let udid = target.udid.clone();
            let provider = target.to_provider(crate::muxd::addr().await, CLIENT_LABEL);
            let proxy = CoreDeviceProxy::connect(&provider).await.map_err(|e| {
                ProtocolError::Connection(format!(
                    "CoreDeviceProxy handshake failed for USB device {udid}: {e}"
                ))
            })?;
            let rsd_port = proxy.tunnel_info().server_rsd_port;
            let mut adapter = proxy.create_software_tunnel()?;
            adapter.set_mss(USB_TUNNEL_MSS);
            let mut handle = adapter.to_async_handle();
            let rsd_stream = handle.connect_to_service_port(rsd_port).await?;
            let host_uuid = deterministic_rsd_host_uuid(&format!("usb:{udid}"));
            let handshake =
                perform_serialized_rsd_handshake(&format!("usb:{udid}"), rsd_stream, host_uuid)
                    .await?;

            let mut sess = Self::from_established(
                udid,
                crate::types::TransportKind::Usb,
                handshake,
                TunnelTransport::Adapter(handle),
                Some(provider),
                timeout,
            );
            Box::pin(sess.start_darwin_push_listener()).await;
            Box::pin(sess.start_supervisor_and_heartbeat(None)).await;
            Ok(sess)
        })
        .await
    }

    /// Connect via an existing `tunneld` daemon (`127.0.0.1:49151` by default).
    pub async fn connect_tunneld(
        udid_filter: Option<&str>,
        tunneld_addr: Option<&str>,
    ) -> ProtocolResult<Self> {
        Self::connect_tunneld_with_timeout(
            udid_filter,
            tunneld_addr,
            Duration::from_secs(DEFAULT_IO_TIMEOUT_SECS),
        )
        .await
    }

    /// Connect via `tunneld` with an explicit I/O timeout.
    pub async fn connect_tunneld_with_timeout(
        udid_filter: Option<&str>,
        tunneld_addr: Option<&str>,
        timeout: Duration,
    ) -> ProtocolResult<Self> {
        with_io_timeout(timeout, "connect_tunneld", async move {
            let addr: SocketAddr = tunneld_addr
                .unwrap_or(DEFAULT_TUNNELD_ADDR)
                .parse()
                .map_err(|e| {
                    ProtocolError::InvalidArgument(format!("invalid tunneld addr: {e}"))
                })?;
            let devs = idevice::tunneld::get_tunneld_devices(addr).await?;
            let (udid, td) = devs
                .into_iter()
                .find(|(u, _)| udid_filter.is_none_or(|want| u.eq_ignore_ascii_case(want)))
                .ok_or_else(|| {
                    ProtocolError::DeviceNotFound("No matching device found in tunneld".to_string())
                })?;

            let mut ip: IpAddr = td
                .tunnel_address
                .parse()
                .map_err(|e| ProtocolError::Connection(format!("invalid tunneld IP: {e}")))?;
            let rsd_stream = ip.connect_to_service_port(td.tunnel_port).await?;
            let host_uuid = deterministic_rsd_host_uuid(&format!("tunneld:{udid}"));
            let handshake =
                perform_serialized_rsd_handshake(&format!("tunneld:{udid}"), rsd_stream, host_uuid)
                    .await?;

            let mut sess = Self::from_established(
                udid,
                crate::types::TransportKind::Tunneld,
                handshake,
                TunnelTransport::TunneldIp(ip),
                None,
                timeout,
            );
            Box::pin(sess.start_darwin_push_listener()).await;
            Box::pin(sess.start_supervisor_and_heartbeat(None)).await;
            Ok(sess)
        })
        .await
    }

    /// Connect over no-root Wi-Fi using cached `RemotePairing` credentials + pure-Rust TLS-PSK
    /// CDTunnel + userspace `jktcp` adapter -> `RsdHandshake`.
    pub async fn connect_wifi(
        ip: &str,
        port: u16,
        udid_filter: Option<&str>,
    ) -> ProtocolResult<Self> {
        Self::connect_wifi_with_timeout(
            ip,
            port,
            udid_filter,
            Duration::from_secs(DEFAULT_IO_TIMEOUT_SECS),
        )
        .await
    }

    /// Connect over no-root Wi-Fi with an explicit I/O timeout per candidate attempt.
    pub async fn connect_wifi_with_timeout(
        ip: &str,
        port: u16,
        udid_filter: Option<&str>,
        timeout: Duration,
    ) -> ProtocolResult<Self> {
        let (clean_ip, inline_port) = split_wifi_host_and_port(ip);
        let requested_port = inline_port.unwrap_or(port);

        let pairings = discover_cached_remote_pairings();
        let candidates: Vec<_> = match udid_filter {
            Some(want) => pairings
                .into_iter()
                .filter(|(u, _)| u.eq_ignore_ascii_case(want))
                .collect(),
            None => pairings,
        };
        if candidates.is_empty() {
            return Err(ProtocolError::Pairing(format_missing_remote_pairing_error(
                udid_filter,
            )));
        }

        let mut loaded_pairings: Vec<(String, RpPairingFile)> = Vec::new();
        for (candidate_udid, path) in candidates {
            if let Ok(rp_file) = load_rp_pairing_file_async(path).await {
                loaded_pairings.push((candidate_udid, rp_file));
            }
        }
        if loaded_pairings.is_empty() {
            return Err(ProtocolError::Pairing(format_missing_remote_pairing_error(
                udid_filter,
            )));
        }

        let parsed_ip = clean_ip.parse::<IpAddr>().ok();
        let endpoint_cache = shared_endpoint_cache();
        let mut effective_port = requested_port;
        let mut used_cached_non_default = false;
        if requested_port == DEFAULT_WIFI_PAIRING_PORT {
            if let Some(cached) = endpoint_cache.find_by_ip(&clean_ip, udid_filter)
                && cached.port > 0
            {
                effective_port = cached.port;
                used_cached_non_default = cached.port != DEFAULT_WIFI_PAIRING_PORT;
            } else if let Some(addr_ip) = parsed_ip {
                let (discovered, default_open) = tokio::join!(
                    probe_ios_wifi_mdns(Duration::from_millis(250)),
                    probe_remote_pairing_tcp_preflight(
                        addr_ip,
                        DEFAULT_WIFI_PAIRING_PORT,
                        Duration::from_millis(250),
                    ),
                );
                if let Some((mdns_port, _matched_udid)) = match_remote_pairing_service(
                    &discovered,
                    Some(addr_ip),
                    udid_filter,
                    &loaded_pairings,
                ) {
                    effective_port = mdns_port;
                } else if default_open {
                    effective_port = DEFAULT_WIFI_PAIRING_PORT;
                }
            }
        } else if requested_port != DEFAULT_WIFI_PAIRING_PORT {
            used_cached_non_default = true;
        }

        match Self::try_wifi_connect_on_port(&clean_ip, effective_port, &loaded_pairings, timeout)
            .await
        {
            Ok(sess) => Ok(sess),
            Err((initial_err, initial_timed_out)) => {
                if is_connection_refused_or_timed_out_message(&initial_err, initial_timed_out) {
                    let _ = endpoint_cache.invalidate_by_ip_or_udid(&clean_ip, udid_filter);
                    let mut fallback_port: Option<u16> = None;
                    if let Some(addr_ip) = parsed_ip {
                        debug!(
                            "Wi-Fi connect to {clean_ip}:{effective_port} failed ({initial_err}); invalidated cache and running 1.5s fresh mDNS discovery"
                        );
                        let fresh_services =
                            probe_ios_wifi_mdns(Duration::from_millis(1_500)).await;
                        if let Some((mdns_port, _matched_udid)) = match_remote_pairing_service(
                            &fresh_services,
                            Some(addr_ip),
                            udid_filter,
                            &loaded_pairings,
                        ) && mdns_port != effective_port
                        {
                            fallback_port = Some(mdns_port);
                        } else if used_cached_non_default
                            && effective_port != DEFAULT_WIFI_PAIRING_PORT
                            && probe_remote_pairing_tcp_preflight(
                                addr_ip,
                                DEFAULT_WIFI_PAIRING_PORT,
                                Duration::from_millis(500),
                            )
                            .await
                        {
                            fallback_port = Some(DEFAULT_WIFI_PAIRING_PORT);
                        }
                    }

                    if let Some(retry_port) = fallback_port {
                        match Self::try_wifi_connect_on_port(
                            &clean_ip,
                            retry_port,
                            &loaded_pairings,
                            timeout,
                        )
                        .await
                        {
                            Ok(sess) => return Ok(sess),
                            Err((retry_err, retry_timed_out)) => {
                                if retry_timed_out {
                                    return Err(ProtocolError::Timeout(retry_err));
                                }
                                return Err(ProtocolError::Connection(retry_err));
                            }
                        }
                    }
                }

                if initial_timed_out {
                    Err(ProtocolError::Timeout(initial_err))
                } else {
                    Err(ProtocolError::Connection(if initial_err.is_empty() {
                        format!("Wi-Fi RemotePairing failed for {clean_ip}:{effective_port}")
                    } else {
                        initial_err
                    }))
                }
            }
        }
    }

    async fn try_wifi_connect_on_port(
        ip: &str,
        effective_port: u16,
        loaded_pairings: &[(String, RpPairingFile)],
        timeout: Duration,
    ) -> Result<Self, (String, bool)> {
        let scoped_ep = ScopedEndpoint::parse(ip, effective_port).ok();
        let mut last_err = String::new();
        let mut timed_out = false;
        for (candidate_udid, rp_template) in loaded_pairings {
            let mut rp_file = rp_template.clone();
            let attempt = tokio::time::timeout(timeout, async {
                let stream = if let Some(ep) = scoped_ep {
                    TcpStream::connect(ep.socket_addr()).await.map_err(|e| {
                        format!("TCP connect to {} failed: {e}", ep.to_canonical_string())
                    })?
                } else {
                    let target_addr = format!("{ip}:{effective_port}");
                    TcpStream::connect(&target_addr)
                        .await
                        .map_err(|e| format!("TCP connect to {target_addr} failed: {e}"))?
                };
                let socket = RpPairingSocket::new(stream);
                let mut client = RemotePairingClient::new(socket, CLIENT_LABEL);
                client.attempt_pair_verify().await.map_err(|e| {
                    format!("RemotePairing verify init failed ({candidate_udid}): {e}")
                })?;
                client.validate_pairing(&mut rp_file).await.map_err(|e| {
                    format!("RemotePairing validate failed ({candidate_udid}): {e}")
                })?;
                let data_port = client
                    .create_tcp_listener()
                    .await
                    .map_err(|e| format!("RemotePairing create_tcp_listener failed: {e}"))?;
                // Preserve SocketAddrV6::scope_id across the secondary tunnel data-port hop (`idevice #107`).
                let data_stream = if let Some(ep) = scoped_ep {
                    let hopped = ep.with_port(data_port);
                    TcpStream::connect(hopped).await.map_err(|e| {
                        format!("TCP connect to tunnel data port {hopped} failed: {e}")
                    })?
                } else {
                    TcpStream::connect((ip, data_port)).await.map_err(|e| {
                        format!("TCP connect to tunnel data port {data_port} failed: {e}")
                    })?
                };
                let tunnel =
                    rp_tunnel::connect_tls_psk_tunnel_native(data_stream, client.encryption_key())
                        .await
                        .map_err(|e| format!("TLS-PSK CDTunnel failed: {e}"))?;

                let info = tunnel.info.clone();
                let our_ip: IpAddr = info
                    .client_address
                    .parse()
                    .map_err(|e| format!("invalid tunnel client IP: {e}"))?;
                let their_ip: IpAddr = info
                    .server_address
                    .parse()
                    .map_err(|e| format!("invalid tunnel server IP: {e}"))?;
                let inner_rw: Box<dyn idevice::ReadWrite + 'static> = Box::new(tunnel.into_inner());
                let mut adapter =
                    idevice::tcp::adapter::Adapter::new(Box::new(inner_rw), our_ip, their_ip);
                adapter.set_mss(compute_wifi_tunnel_mss(ip, u64::from(info.mtu)));
                let mut handle = adapter.to_async_handle();
                let rsd_stream = handle
                    .connect_to_service_port(info.server_rsd_port)
                    .await
                    .map_err(|e| format!("RSD port connect failed: {e}"))?;
                let tunnel_key = format!("wifi:{candidate_udid}");
                let host_uuid = deterministic_rsd_host_uuid(&tunnel_key);
                let handshake =
                    perform_serialized_rsd_handshake(&tunnel_key, rsd_stream, host_uuid)
                        .await
                        .map_err(|e| format!("RSD handshake failed: {e}"))?;

                let mut sess = Self::from_established(
                    candidate_udid.clone(),
                    crate::types::TransportKind::Wifi,
                    handshake,
                    TunnelTransport::Adapter(handle),
                    None,
                    timeout,
                );
                sess.connected_wifi_port = Some(effective_port);
                if let Some(ep) = scoped_ep {
                    let _ =
                        shared_endpoint_cache().save_verified(candidate_udid, candidate_udid, ep);
                }
                Box::pin(sess.start_darwin_push_listener()).await;
                Box::pin(sess.start_supervisor_and_heartbeat(scoped_ep)).await;
                Ok::<Self, String>(sess)
            })
            .await;

            match attempt {
                Ok(Ok(sess)) => return Ok(sess),
                Ok(Err(msg)) => {
                    last_err = msg;
                }
                Err(_) => {
                    timed_out = true;
                    last_err = format!(
                        "Wi-Fi RemotePairing to {ip}:{effective_port} timed out after {:.1}s",
                        timeout.as_secs_f64()
                    );
                }
            }
        }
        Err((last_err, timed_out))
    }

    /// Names of all RSD services currently advertised by the connected iPhone.
    pub fn rsd_service_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.handshake.services.keys().cloned().collect();
        names.sort();
        names
    }

    /// Structured live RSD service inventory used by 4-stage DDI preflight diagnostics.
    pub fn rsd_service_inventory(&self) -> std::collections::BTreeMap<String, RsdServiceEntry> {
        self.handshake
            .services
            .iter()
            .map(|(name, svc)| {
                (
                    name.clone(),
                    RsdServiceEntry {
                        service_name: name.clone(),
                        port: svc.port,
                        uses_remote_xpc: svc.uses_remote_xpc,
                        features: svc.features.clone().unwrap_or_default(),
                    },
                )
            })
            .collect()
    }

    /// Runs the 4-stage iOS preflight & DDI-aware doctor evaluation against this live session.
    pub async fn preflight_report(&mut self) -> PreflightReport {
        let info = self.device_info().await.ok();
        let rsd_services = self.rsd_service_inventory();
        let ddi_mounted = rsd_services.keys().any(|k| {
            k.contains("coredevice.displayservice")
                || k.contains("coredevice.hid.")
                || k.contains("coredevice.pasteboardservice")
                || k.contains("remoteAXService")
        });
        let os_version = info.as_ref().and_then(|i| i.ios_version.clone());
        let snap = PreflightSnapshot {
            device_id: self.udid.clone(),
            reachable: true,
            paired_and_trusted: true,
            os_version,
            developer_mode_enabled: Some(true),
            ddi_mounted,
            mounted_ddi_build_before: None,
            mounted_ddi_build_after: None,
            remount_owner: None,
            cryptex_install_timed_out: false,
            rsd_services,
        };
        evaluate_preflight(&snap)
    }

    /// Current gesture geometry generation (bumped on every orientation change).
    pub fn geometry_generation(&self) -> u64 {
        self.geometry_fence.generation()
    }

    /// Last HID cold-start warmup telemetry receipt, if the DisplayService gate has been warmed.
    pub fn warmup_receipt(&self) -> Option<HidWarmupReceipt> {
        self.hid_gate.as_ref().map(HidAuthGate::warmup_receipt)
    }

    /// Access the live CoreDevice 699.2 [`DarwinPushEngine`] tracking lock/blanked/AOD/app transitions.
    pub fn darwin_push_engine(&self) -> &DarwinPushEngine {
        &self.darwin_push
    }

    /// Subscribe to live [`DarwinPushEvent`] broadcasts from the session's [`DarwinPushEngine`]
    /// for `<5ms` zero-poll wakeup in `wait` / `wait_ready` / `wait_auth`.
    pub fn subscribe_darwin_push(&self) -> tokio::sync::broadcast::Receiver<DarwinPushEvent> {
        self.darwin_push.subscribe()
    }

    /// Monotonic counter incremented on every live Darwin notification delivered by the background
    /// notification proxy stream (used to invalidate cached AX / lock-state assumptions).
    pub fn darwin_push_epoch(&self) -> u64 {
        self.push_epoch.load(Ordering::Acquire)
    }

    /// Latest [`DarwinPushSnapshot`] from the session's [`DarwinPushEngine`].
    pub async fn darwin_push_snapshot(&self) -> DarwinPushSnapshot {
        self.darwin_push.snapshot().await
    }

    /// Monotonic sequence epoch of the most recent lock/blank/keybag Darwin notification
    /// (whether stateful or name-only), so callers can detect transitions without trusting
    /// stale cached lock state.
    pub async fn last_lock_change_epoch(&self) -> u64 {
        self.darwin_push.last_lock_change_epoch().await
    }

    /// Best-effort spawn of a live background Darwin notification listener over RSD
    /// (`com.apple.mobile.notification_proxy.remote` / `.shim.remote`) or USB lockdown
    /// (`com.apple.mobile.notification_proxy`) feeding [`Self::darwin_push`].
    async fn start_darwin_push_listener(&mut self) {
        use futures::StreamExt;

        self.stop_darwin_push_listener();
        let notifications = DarwinPushEngine::subscribed_notifications();
        let probe_timeout = self.io_timeout.min(Duration::from_secs(3));

        type DarwinNotificationStream = std::pin::Pin<
            Box<dyn futures::Stream<Item = Result<String, idevice::IdeviceError>> + Send>,
        >;

        // 1. Try RemoteXPC-native notification proxy over RSD (iOS 17+)
        let stream: Option<DarwinNotificationStream> = if let Ok(mut remote_np) = self
            .tunnel
            .connect_service_with_timeout::<RemoteNotificationProxyClient<Box<dyn idevice::ReadWrite + 'static>>>(
                &mut self.handshake,
                probe_timeout,
            )
            .await
        {
            match tokio::time::timeout(
                probe_timeout,
                remote_np.observe_notifications(notifications),
            )
            .await
            {
                Ok(Ok(())) => Some(remote_np.into_stream()),
                Ok(Err(err)) => {
                    debug!("RemoteNotificationProxyClient observe failed: {err}");
                    None
                }
                Err(_) => {
                    debug!("RemoteNotificationProxyClient observe timed out");
                    None
                }
            }
        } else if let Ok(mut shim_np) = self
            .tunnel
            .connect_service_with_timeout::<NotificationProxyClient>(
                &mut self.handshake,
                probe_timeout,
            )
            .await
        {
            // 2. Fallback to RSD shim notification proxy
            match tokio::time::timeout(
                probe_timeout,
                shim_np.observe_notifications(notifications),
            )
            .await
            {
                Ok(Ok(())) => Some(shim_np.into_stream()),
                Ok(Err(err)) => {
                    debug!("NotificationProxyClient (RSD shim) observe failed: {err}");
                    None
                }
                Err(_) => {
                    debug!("NotificationProxyClient (RSD shim) observe timed out");
                    None
                }
            }
        } else if let Some(ref provider) = self.usb_provider {
            // 3. Fallback to USB lockdown notification proxy
            match tokio::time::timeout(probe_timeout, NotificationProxyClient::connect(provider))
                .await
            {
                Ok(Ok(mut usb_np)) => {
                    match tokio::time::timeout(
                        probe_timeout,
                        usb_np.observe_notifications(notifications),
                    )
                    .await
                    {
                        Ok(Ok(())) => Some(usb_np.into_stream()),
                        Ok(Err(err)) => {
                            debug!("NotificationProxyClient (USB) observe failed: {err}");
                            None
                        }
                        Err(_) => None,
                    }
                }
                _ => None,
            }
        } else {
            None
        };

        let Some(mut stream) = stream else {
            return;
        };
        let engine = self.darwin_push.clone();
        let epoch = Arc::clone(&self.push_epoch);
        let ax_epoch = Arc::clone(&self.ax_invalidation_epoch);
        let device_info_port = self
            .handshake
            .services
            .get(DEVICE_INFO_SERVICE)
            .map(|svc| svc.port);
        let mut probe_tunnel = self.tunnel.clone();

        // Coalesce live lock/backlight probes onto a single background worker guarded by
        // `DarwinPushEngine::current_lock_generation()` so probes never stall notification
        // intake on `stream.next()` and never commit stale readings after newer notifications
        // or stream exit.
        let pending_probe = Arc::new(std::sync::Mutex::new(PendingPushProbe::default()));
        let probe_notify = Arc::new(tokio::sync::Notify::new());
        let probe_guard = device_info_port.map(|port| {
            let worker_engine = engine.clone();
            let worker_epoch = Arc::clone(&epoch);
            let worker_ax_epoch = Arc::clone(&ax_epoch);
            let worker_pending = Arc::clone(&pending_probe);
            let worker_notify = Arc::clone(&probe_notify);
            AbortOnDrop(tokio::spawn(async move {
                loop {
                    worker_notify.notified().await;
                    loop {
                        let req = {
                            let mut guard = worker_pending
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            guard.take()
                        };
                        let Some(req) = req else {
                            break;
                        };
                        if probe_live_lock_or_backlight_on_push(
                            &mut probe_tunnel,
                            port,
                            req.lock_generation,
                            req.backlight_generation,
                            req.want_lock,
                            req.want_backlight,
                            &worker_engine,
                        )
                        .await
                        {
                            worker_epoch.fetch_add(1, Ordering::AcqRel);
                            worker_ax_epoch.fetch_add(1, Ordering::AcqRel);
                        }
                    }
                }
            }))
        });

        let handle = tokio::spawn(async move {
            let _probe_guard = probe_guard;
            while let Some(item) = stream.next().await {
                match item {
                    Ok(notif_name) => {
                        let ev = engine
                            .ingest_payload(&serde_json::json!({ "Name": notif_name }))
                            .await;
                        epoch.fetch_add(1, Ordering::AcqRel);
                        if let Some(event) = ev {
                            if darwin_notification_invalidates_ax(&event.notification) {
                                ax_epoch.fetch_add(1, Ordering::AcqRel);
                            }
                            if event.state_value.is_none() && device_info_port.is_some() {
                                let want_lock = matches!(
                                    event.notification,
                                    DarwinNotificationName::SpringBoardLockState
                                        | DarwinNotificationName::KeybagLockStatus
                                );
                                let want_backlight = event.notification
                                    == DarwinNotificationName::SpringBoardHasBlankedScreen;
                                if want_lock || want_backlight {
                                    let lock_gen = engine.current_lock_generation().await;
                                    let bl_gen = engine.current_backlight_generation().await;
                                    {
                                        let mut guard = pending_probe
                                            .lock()
                                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                                        guard.schedule(lock_gen, bl_gen, want_lock, want_backlight);
                                    }
                                    probe_notify.notify_one();
                                }
                            }
                        }
                    }
                    Err(err) => {
                        debug!("Darwin notification proxy stream ended: {err}");
                        break;
                    }
                }
            }
            // Push stream exited (EOF or error): invalidate cached push booleans and bump both
            // probe generations so no in-flight probe can commit stale telemetry after disconnect.
            engine.invalidate_on_stream_exit().await;
            epoch.fetch_add(1, Ordering::AcqRel);
            ax_epoch.fetch_add(1, Ordering::AcqRel);
        });
        self.push_task = Some(handle);
    }

    /// Stop the background Darwin notification listener task, if running, and synchronously
    /// invalidate cached push state so callers never trust stale lock/blank telemetry after an
    /// explicit stop.
    pub fn stop_darwin_push_listener(&mut self) {
        self.cached_lock = None;
        if let Some(task) = self.push_task.take() {
            task.abort();
            self.darwin_push.invalidate_on_stream_exit_sync();
            self.push_epoch.fetch_add(1, Ordering::AcqRel);
            self.ax_invalidation_epoch.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// Latest dual-connection [`PasteboardPoolSnapshot`], if the pasteboard pool has been opened.
    pub async fn pasteboard_pool_snapshot(&self) -> Option<PasteboardPoolSnapshot> {
        match self.pasteboard_pool.as_ref() {
            Some(pool) => Some(pool.snapshot().await),
            None => None,
        }
    }

    async fn open_core_device_service(
        &mut self,
        service_name: &str,
    ) -> ProtocolResult<CoreDeviceServiceClient<Box<dyn idevice::ReadWrite + 'static>>> {
        let svc =
            self.handshake
                .services
                .get(service_name)
                .ok_or_else(|| ProtocolError::Service {
                    service: service_name.to_string(),
                    message: "service not advertised in RSD handshake".to_string(),
                })?;
        let port = svc.port;
        let timeout = self.io_timeout;
        with_io_timeout(
            timeout,
            &format!("open_core_device_service({service_name})"),
            async {
                let stream = self.tunnel.connect_port_inner(port).await?;
                CoreDeviceServiceClient::new(stream)
                    .await
                    .map_err(ProtocolError::Idevice)
            },
        )
        .await
    }

    async fn ensure_device_info_client(
        &mut self,
    ) -> ProtocolResult<&mut CoreDeviceServiceClient<Box<dyn idevice::ReadWrite + 'static>>> {
        self.sync_supervisor_invalidation();
        if self.device_info_client.is_none() {
            let svc = self.open_core_device_service(DEVICE_INFO_SERVICE).await?;
            self.device_info_client = Some(svc);
        }
        Ok(self.device_info_client.as_mut().unwrap())
    }

    async fn invoke_device_info_cached(
        &mut self,
        feature: &str,
        args: plist::Dictionary,
        timeout: Duration,
    ) -> ProtocolResult<plist::Value> {
        let first = with_io_timeout(timeout, feature, async {
            let svc = self.ensure_device_info_client().await?;
            svc.invoke_with_plist(feature, args.clone())
                .await
                .map_err(ProtocolError::Idevice)
        })
        .await;
        match first {
            Ok(val) => Ok(val),
            Err(err) => {
                self.device_info_client = None;
                if matches!(
                    err,
                    ProtocolError::Timeout(_) | ProtocolError::Service { .. }
                ) {
                    return Err(err);
                }
                let lower = err.to_string().to_ascii_lowercase();
                if lower.contains("not implemented") || lower.contains("unsupported") {
                    return Err(err);
                }
                debug!("cached deviceinfo client failed for {feature} ({err}); reconnecting once");
                with_io_timeout(timeout, feature, async {
                    let svc = self.ensure_device_info_client().await?;
                    svc.invoke_with_plist(feature, args)
                        .await
                        .map_err(ProtocolError::Idevice)
                })
                .await
            }
        }
    }

    async fn ensure_app_service_client(
        &mut self,
        timeout: Duration,
    ) -> ProtocolResult<&mut AppServiceClient<Box<dyn idevice::ReadWrite + 'static>>> {
        self.sync_supervisor_invalidation();
        if self.app_service_client.is_none() {
            let client: AppServiceClient<Box<dyn idevice::ReadWrite + 'static>> = self
                .tunnel
                .connect_service_with_timeout(&mut self.handshake, timeout)
                .await?;
            self.app_service_client = Some(client);
        }
        Ok(self.app_service_client.as_mut().unwrap())
    }

    async fn ensure_indigo_hid_client(
        &mut self,
        timeout: Duration,
    ) -> ProtocolResult<&mut IndigoHidClient<Box<dyn idevice::ReadWrite + 'static>>> {
        self.sync_supervisor_invalidation();
        if self.indigo_hid_client.is_none() {
            let client: IndigoHidClient<Box<dyn idevice::ReadWrite + 'static>> = self
                .tunnel
                .connect_service_with_timeout(&mut self.handshake, timeout)
                .await?;
            self.indigo_hid_client = Some(client);
        }
        Ok(self.indigo_hid_client.as_mut().unwrap())
    }

    /// Reads the device lock state through the same iOS 27.3-safe path used by
    /// [`Self::device_info`].
    ///
    /// Returns `Ok(None)` when the state cannot be determined. Callers treat
    /// that as "carry on" rather than "locked": an unanswerable query must never
    /// block work that would have succeeded.
    pub async fn lock_state(&mut self) -> ProtocolResult<Option<bool>> {
        if self.getlockstate_unsupported {
            return Ok(None);
        }
        let timeout = self.io_timeout;
        match self
            .invoke_device_info_cached(
                "com.apple.coredevice.feature.getlockstate",
                plist::Dictionary::new(),
                timeout,
            )
            .await
        {
            Ok(p) => {
                let locked = parse_lockstate_response(&plist_to_json(&p)).locked;
                if let Some(is_locked) = locked {
                    self.darwin_push.record_live_lock_probe(is_locked).await;
                }
                Ok(locked)
            }
            Err(ProtocolError::Service { .. }) => {
                self.getlockstate_unsupported = true;
                Ok(None)
            }
            Err(err) => {
                if is_getlockstate_unimplemented_error(&err) {
                    self.getlockstate_unsupported = true;
                }
                // iOS 27.3 beta safe path: never surface "PasswordProtected" in
                // place of a lock state, and never guess "locked" here.
                debug!("getlockstate unavailable while checking lock state: {err}");
                Ok(None)
            }
        }
    }

    /// Combinations of the signals that actually exist on this device.
    ///
    /// `getlockstate` is authoritative when the iOS build implements it, but
    /// iOS 27.2.1 answers `Action ... is not implemented`, so the accessibility
    /// tree is used as a second opinion: the CoverSheet exposes itself there.
    ///
    /// When the Darwin push listener is live and neither `lock_generation` nor
    /// `backlight_generation` has changed (and `lock_state_dirty == false`), reuses the
    /// generation-keyed cached classification for up to `LOCK_CACHE_TTL` (30 s).
    async fn effective_lock(&mut self) -> ProtocolResult<EffectiveLockClassification> {
        let push_alive = self.push_task.as_ref().is_some_and(|t| !t.is_finished());
        if push_alive && let Some(cached) = self.cached_lock {
            let snap = self.darwin_push.snapshot().await;
            let lock_gen = self.darwin_push.current_lock_generation().await;
            let bl_gen = self.darwin_push.current_backlight_generation().await;
            if cached_lock_is_valid(
                &cached,
                push_alive,
                &snap,
                lock_gen,
                bl_gen,
                std::time::Instant::now(),
                LOCK_CACHE_TTL,
            ) {
                return Ok(cached.classification);
            }
        }

        let getlockstate = self.lock_state().await?;

        let mut aod_state = DisplayAodState::Unknown;
        let ax_probe = if getlockstate.is_some() {
            AxProbeSignal::Unavailable
        } else {
            aod_state = self.probe_backlight().await;
            if aod_state.is_non_interactive() {
                // Accessibility keeps reporting the last foreground app while
                // the display sleeps, so its answer would be stale and would
                // override the backlight evidence.
                AxProbeSignal::Unavailable
            } else {
                self.probe_ax_lock_signal().await
            }
        };

        let snap = self.darwin_push.snapshot().await;
        let inputs = EffectiveLockInputs {
            getlockstate,
            ax_probe,
            aod_state,
            darwin_push: Some(snap.clone()),
            ..EffectiveLockInputs::default()
        };
        let classification = classify_effective_lock_state(&inputs);
        if push_alive
            && !snap.lock_state_dirty
            && classification != EffectiveLockClassification::Unknown
        {
            let lock_generation = self.darwin_push.current_lock_generation().await;
            let backlight_generation = self.darwin_push.current_backlight_generation().await;
            self.cached_lock = Some(CachedLockClassification {
                classification,
                lock_generation,
                backlight_generation,
                cached_at: std::time::Instant::now(),
            });
        } else {
            self.cached_lock = None;
        }
        Ok(classification)
    }

    /// Best-effort answer to "was that timeout because the phone is locked?".
    ///
    /// Only consulted *after* an app-service call has already failed, so a wrong
    /// answer can weaken the explanation but never block work that would have
    /// succeeded.
    async fn locked_or_asleep(&mut self) -> bool {
        if let Ok(Some(locked)) = self.lock_state().await {
            return locked;
        }
        // A device that is awake and unlocked answers AX in well under a second,
        // so a cover sheet, an empty tree, or silence all point the same way.
        if matches!(
            self.probe_ax_lock_signal().await,
            AxProbeSignal::CoverSheetDetected | AxProbeSignal::EmptyTree | AxProbeSignal::TimedOut
        ) {
            return true;
        }

        // Nothing conclusive: the caller keeps its original timeout error and
        // the CLI attaches a lock hint to it.
        false
    }

    /// Reads the display backlight state reported by `getdisplayinfo`.
    ///
    /// This is the one piece of lock-adjacent telemetry that this iOS build does
    /// expose (`getlockstate` answers "not implemented"), and it distinguishes a
    /// sleeping display from an awake one.
    async fn probe_backlight(&mut self) -> DisplayAodState {
        let now = std::time::Instant::now();
        if let Some((probed_at, state)) = self.last_backlight_probe
            && now.saturating_duration_since(probed_at) < BACKLIGHT_PROBE_CACHE_TTL
        {
            return state;
        }
        let timeout = self.io_timeout.min(Duration::from_secs(5));
        let probe = self
            .invoke_device_info_cached(
                "com.apple.coredevice.feature.getdisplayinfo",
                plist::Dictionary::new(),
                timeout,
            )
            .await;
        let state = match probe {
            Ok(p) => {
                let disp_json = plist_to_json(&p);
                self.update_active_display_from_json(&disp_json);
                disp_json
                    .get("backlightState")
                    .and_then(|v| v.as_str())
                    .map_or(DisplayAodState::Unknown, DisplayAodState::from_wire)
            }
            Err(err) => {
                debug!("backlight probe failed: {err}");
                DisplayAodState::Unknown
            }
        };
        if state != DisplayAodState::Unknown {
            self.darwin_push.update_aod_state(state).await;
            self.last_backlight_probe = Some((now, state));
        }
        state
    }

    /// One bounded AX read, reduced to a lock signal.
    async fn probe_ax_lock_signal(&mut self) -> AxProbeSignal {
        self.probe_ax_lock_signal_with_budget(Duration::from_secs(3))
            .await
    }

    async fn probe_ax_lock_signal_with_budget(&mut self, budget: Duration) -> AxProbeSignal {
        // AX is normally the fastest service on a healthy device; bound it tightly and respect
        // `ax_unhealthy_until` so an AX-unresponsive build does not stall every `launch_app` by 8s.
        match self
            .read_ax_screen_probe(Some(Duration::from_secs(5)), budget)
            .await
        {
            Ok((_, screen)) => {
                if classify_lock_from_ax(&screen) == Some(true) {
                    AxProbeSignal::CoverSheetDetected
                } else if screen.elements.is_empty() {
                    AxProbeSignal::EmptyTree
                } else {
                    AxProbeSignal::AvailableUnlocked
                }
            }
            Err(ProtocolError::AxTimeout(_) | ProtocolError::Timeout(_)) => AxProbeSignal::TimedOut,
            Err(err) => {
                debug!("AX lock probe failed: {err}");
                AxProbeSignal::Unavailable
            }
        }
    }

    /// Refuses to start an AppService operation on a locked device.
    ///
    /// AppService requests simply never answer while the iPhone is locked, so
    /// without this check the caller waits out the whole I/O timeout and gets an
    /// opaque `TIMEOUT`. Detecting the lock up front turns that into an
    /// actionable `DEVICE_LOCKED`, and when
    /// `AGENT_IPHONE_WAIT_UNLOCK_SECS` is set the call waits for the human to
    /// unlock instead of failing immediately.
    async fn ensure_unlocked(&mut self, operation: &str) -> ProtocolResult<()> {
        match self.effective_lock().await? {
            // Unlocked, or not determinable: proceed rather than block work that
            // would have succeeded.
            EffectiveLockClassification::Unlocked | EffectiveLockClassification::Unknown => {
                return Ok(());
            }
            EffectiveLockClassification::Locked | EffectiveLockClassification::AodLocked => {}
        }

        let budget = parse_wait_unlock_budget(std::env::var(WAIT_UNLOCK_ENV).ok().as_deref());
        if budget.is_zero() {
            return Err(ProtocolError::DeviceLocked {
                operation: operation.to_string(),
            });
        }

        debug!(
            operation,
            budget_secs = budget.as_secs_f64(),
            "device is locked; waiting for it to be unlocked"
        );
        let mut push_rx = self.darwin_push.subscribe();
        let deadline = tokio::time::Instant::now() + budget;
        while tokio::time::Instant::now() < deadline {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            let step = Duration::from_millis(500).min(remaining);
            tokio::select! {
                _ = tokio::time::sleep(step) => {}
                _ = push_rx.recv() => {}
            }
            // Force a fresh live multi-signal evaluation (works on iOS 27.2.1/27.3 where
            // `getlockstate` is unimplemented and returns `Ok(None)`).
            self.cached_lock = None;
            if matches!(
                self.effective_lock().await,
                Ok(EffectiveLockClassification::Unlocked)
            ) {
                return Ok(());
            }
        }
        Err(ProtocolError::DeviceLocked {
            operation: operation.to_string(),
        })
    }

    /// Query CoreDevice `getdeviceinfo`, `getdisplayinfo`, and iOS 27.3-safe `getlockstate`.
    pub async fn device_info(&mut self) -> ProtocolResult<PhysicalDeviceInfo> {
        let mut warnings = Vec::new();
        let mut dev_json = serde_json::Value::Null;
        let mut disp_json = serde_json::Value::Null;
        let mut lock_res: LockStateResult;
        let timeout = self.io_timeout;

        if self.handshake.services.contains_key(DEVICE_INFO_SERVICE) {
            match self
                .invoke_device_info_cached(
                    "com.apple.coredevice.feature.getdeviceinfo",
                    plist::Dictionary::new(),
                    timeout,
                )
                .await
            {
                Ok(p) => {
                    dev_json = plist_to_json(&p);
                }
                Err(err @ ProtocolError::Timeout(_)) => return Err(err),
                Err(err) => {
                    debug!("getdeviceinfo failed (continuing with partial info): {err}");
                }
            }
            match self
                .invoke_device_info_cached(
                    "com.apple.coredevice.feature.getdisplayinfo",
                    plist::Dictionary::new(),
                    timeout,
                )
                .await
            {
                Ok(p) => {
                    disp_json = plist_to_json(&p);
                    self.update_active_display_from_json(&disp_json);
                    debug!("getdisplayinfo: {disp_json}");
                }
                Err(err @ ProtocolError::Timeout(_)) => return Err(err),
                Err(err) => {
                    debug!("getdisplayinfo failed (continuing with partial info): {err}");
                }
            }
            if self.getlockstate_unsupported {
                if let Some(push_locked) = self.darwin_push.snapshot().await.known_lock_state() {
                    lock_res = crate::lockstate::LockStateResult {
                        locked: Some(push_locked),
                        source: "darwin_push".to_string(),
                        warning: None,
                    };
                } else {
                    lock_res = fallback_on_lockstate_error("getlockstate not implemented", None);
                }
            } else {
                match self
                    .invoke_device_info_cached(
                        "com.apple.coredevice.feature.getlockstate",
                        plist::Dictionary::new(),
                        timeout,
                    )
                    .await
                {
                    Ok(p) => {
                        lock_res = parse_lockstate_response(&plist_to_json(&p));
                    }
                    Err(err @ ProtocolError::Timeout(_)) => return Err(err),
                    Err(err) => {
                        if is_getlockstate_unimplemented_error(&err) {
                            self.getlockstate_unsupported = true;
                        }
                        // iOS 27.3 beta safe path: NEVER fall back to PasswordProtected!
                        if let Some(push_locked) =
                            self.darwin_push.snapshot().await.known_lock_state()
                        {
                            lock_res = crate::lockstate::LockStateResult {
                                locked: Some(push_locked),
                                source: "darwin_push".to_string(),
                                warning: None,
                            };
                        } else {
                            lock_res = fallback_on_lockstate_error(&err.to_string(), None);
                        }
                    }
                }
            }
        } else {
            lock_res = fallback_on_lockstate_error("deviceinfo service unavailable", None);
        }

        if lock_res.locked.is_none() {
            // When `getlockstate` is unimplemented (e.g. iOS 27.2.1/27.3) and Darwin push has not
            // observed a lock transition yet, combine the already-fetched `backlightState` with a
            // tightly bounded RemoteAX probe so `status` and `home` escape accurately distinguish
            // unlocked apps, CoverSheet lock screens, and sleeping displays within <2s.
            let aod_state = disp_json
                .get("backlightState")
                .and_then(|v| v.as_str())
                .map_or(DisplayAodState::Unknown, DisplayAodState::from_wire);
            if aod_state != DisplayAodState::Unknown {
                self.darwin_push.update_aod_state(aod_state).await;
                self.last_backlight_probe = Some((std::time::Instant::now(), aod_state));
            }
            let ax_probe = if aod_state.is_non_interactive() {
                AxProbeSignal::Unavailable
            } else {
                self.probe_ax_lock_signal_with_budget(Duration::from_millis(1800))
                    .await
            };
            let snap = self.darwin_push.snapshot().await;
            let evaluated = evaluate_effective_lock_state(&EffectiveLockInputs {
                getlockstate: None,
                darwin_push: Some(snap),
                aod_state,
                ax_probe,
                ..EffectiveLockInputs::default()
            });
            if evaluated.locked.is_some() {
                lock_res = evaluated;
            }
        }

        if let Some(w) = lock_res.warning.take() {
            warnings.push(w);
        }

        // Supplement name/product/iOS version from RSD properties or USB Lockdown (never PasswordProtected!)
        let mut device_name = dev_json
            .get("name")
            .or_else(|| dev_json.get("deviceProperties").and_then(|d| d.get("name")))
            .and_then(|v| v.as_str())
            .map(ToString::to_string)
            .or_else(|| {
                self.handshake
                    .properties
                    .get("DeviceName")
                    .and_then(plist::Value::as_string)
                    .map(ToString::to_string)
            });
        let mut product_type = dev_json
            .get("productType")
            .or_else(|| {
                dev_json
                    .get("hardwareProperties")
                    .and_then(|h| h.get("productType"))
            })
            .and_then(|v| v.as_str())
            .map(ToString::to_string)
            .or_else(|| {
                self.handshake
                    .properties
                    .get("ProductType")
                    .and_then(plist::Value::as_string)
                    .map(ToString::to_string)
            });
        let mut ios_version = dev_json
            .get("osVersion")
            .and_then(|v| v.as_str())
            .map(ToString::to_string)
            .or_else(|| {
                self.handshake
                    .properties
                    .get("OSVersion")
                    .and_then(plist::Value::as_string)
                    .map(ToString::to_string)
            });
        let mut build_version = dev_json
            .get("buildVersion")
            .and_then(|v| v.as_str())
            .map(ToString::to_string)
            .or_else(|| {
                self.handshake
                    .properties
                    .get("BuildVersion")
                    .and_then(plist::Value::as_string)
                    .map(ToString::to_string)
            });

        let mut developer_mode_enabled = None;
        let mut ddi_mounted = None;

        if let Some(ref provider) = self.usb_provider {
            let usb_timeout = self.io_timeout.min(Duration::from_secs(5));
            let _ = tokio::time::timeout(
                usb_timeout,
                Box::pin(async {
                    if let Ok(mut lc) = LockdownClient::connect(provider).await {
                        if device_name.is_none() {
                            if let Ok(v) = lc.get_value(Some("DeviceName"), None).await {
                                device_name = v.as_string().map(ToString::to_string);
                            }
                        }
                        if product_type.is_none() {
                            if let Ok(v) = lc.get_value(Some("ProductType"), None).await {
                                product_type = v.as_string().map(ToString::to_string);
                            }
                        }
                        if ios_version.is_none() {
                            if let Ok(v) = lc.get_value(Some("ProductVersion"), None).await {
                                ios_version = v.as_string().map(ToString::to_string);
                            }
                        }
                        if build_version.is_none() {
                            if let Ok(v) = lc.get_value(Some("BuildVersion"), None).await {
                                build_version = v.as_string().map(ToString::to_string);
                            }
                        }
                        if let Ok(v) = lc
                            .get_value(
                                Some("DeveloperModeStatus"),
                                Some("com.apple.security.mac.amfi"),
                            )
                            .await
                        {
                            developer_mode_enabled = v.as_boolean();
                        }
                    }
                    if let Ok(mut mounter) = ImageMounter::connect(provider).await {
                        if let Ok(imgs) = mounter.copy_devices().await {
                            ddi_mounted = Some(!imgs.is_empty());
                        }
                        if developer_mode_enabled.is_none() {
                            if let Ok(dm) = mounter.query_developer_mode_status().await {
                                developer_mode_enabled = Some(dm);
                            }
                        }
                    }
                }),
            )
            .await;
        }

        let (screen_width, screen_height, point_width, point_height, scale, orientation) =
            parse_display_info_fields(&disp_json);

        let device_class = product_type
            .as_deref()
            .map(DeviceClass::from_product_type)
            .unwrap_or(DeviceClass::IPhone);

        Ok(PhysicalDeviceInfo {
            connected: true,
            udid: self.udid.clone(),
            device_name,
            product_type,
            device_class,
            ios_version,
            build_version,
            transport: self.transport_kind,
            screen_width,
            screen_height,
            point_width,
            point_height,
            scale,
            orientation,
            locked: lock_res.locked,
            lock_state_source: Some(lock_res.source),
            warnings,
            developer_mode_enabled,
            ddi_mounted,
            rsd_services: self.rsd_service_names(),
        })
    }

    async fn ensure_screen_capture_client(
        &mut self,
    ) -> ProtocolResult<&mut ScreenCaptureServiceClient<Box<dyn idevice::ReadWrite + 'static>>>
    {
        if self.screen_capture_client.is_none() {
            let timeout = self.io_timeout;
            let client: ScreenCaptureServiceClient<Box<dyn idevice::ReadWrite + 'static>> = self
                .tunnel
                .connect_service_with_timeout(&mut self.handshake, timeout)
                .await?;
            self.screen_capture_client = Some(client);
        }
        Ok(self.screen_capture_client.as_mut().unwrap())
    }

    async fn take_screenshot_on_cached_client(&mut self, jpeg: bool) -> ProtocolResult<Vec<u8>> {
        self.sync_supervisor_invalidation();
        let fmt = if jpeg {
            ImageFormat::Jpeg
        } else {
            ImageFormat::Png
        };
        let timeout = if self.transport_kind == crate::types::TransportKind::Wifi {
            self.io_timeout.max(WIFI_SCREENSHOT_MIN_TIMEOUT)
        } else {
            self.io_timeout
        };
        let mut display_uid = self.active_display_unique_id.clone();
        // Transient socket resets happen right after launching Metal/AVCapture camera apps
        // (Camera, FaceTime, Magnifier). Allow up to 2 fresh-client retries with brief backoff
        // for PNG, but never retry deterministic format rejections (such as unsupported JPEG).
        let retry_backoffs: &[Duration] = if jpeg {
            &[]
        } else {
            &[Duration::from_millis(300), Duration::from_millis(700)]
        };

        let mut attempt = 0usize;
        loop {
            let op = if attempt == 0 {
                "screenshot"
            } else {
                "screenshot(retry)"
            };
            let uid_arg = display_uid.clone();
            let res = with_io_timeout(timeout, op, async {
                let client = self.ensure_screen_capture_client().await?;
                client
                    .take_screenshot(uid_arg.as_deref(), fmt)
                    .await
                    .map_err(ProtocolError::Idevice)
            })
            .await;

            match res {
                Ok(bytes) => return Ok(bytes),
                Err(err) => {
                    if is_screenshot_format_rejected_error(&err) {
                        // Schema rejection leaves the XPC channel completely healthy; do not drop
                        // the persistent client or waste a reconnect retrying the same format.
                        return Err(err);
                    }
                    self.screen_capture_client = None;
                    if matches!(err, ProtocolError::Timeout(_))
                        || !is_transient_screenshot_error(&err)
                        || attempt >= retry_backoffs.len()
                    {
                        return Err(err);
                    }
                    let backoff = retry_backoffs[attempt];
                    debug!(
                        attempt = attempt + 1,
                        backoff_ms = backoff.as_millis() as u64,
                        "persistent ScreenCaptureServiceClient failed ({err}); reconnecting after backoff"
                    );
                    // If an explicit displayUniqueID was rejected (e.g. after fold/camera
                    // transition), fall back to `None` on retry so capture self-heals cleanly.
                    if display_uid.is_some() {
                        self.active_display_unique_id = None;
                        display_uid = None;
                    }
                    tokio::time::sleep(backoff).await;
                    attempt += 1;
                }
            }
        }
    }

    /// Capture a native PNG or JPEG screenshot via persistent `ScreenCaptureServiceClient`.
    ///
    /// When `jpeg == true`, requests on-device hardware JPEG encoding (~150-250 KB vs ~5.1 MB PNG,
    /// ~25x less Wi-Fi `jktcp` payload) and falls back seamlessly to PNG if an older firmware
    /// rejects `requestedFormat = "jpeg"`. Automatically normalizes 16-bit Display-P3 PNGs to
    /// 8-bit PNGs off the Tokio worker thread when `jpeg == false` (or on PNG fallback).
    pub async fn screenshot(&mut self, jpeg: bool) -> ProtocolResult<Vec<u8>> {
        if jpeg && !self.screencapture_jpeg_unsupported {
            match self.take_screenshot_on_cached_client(true).await {
                Ok(bytes) if !bytes.is_empty() => return Ok(bytes),
                Ok(_) => {
                    debug!("device returned empty JPEG screenshot; caching PNG fallback");
                    self.screencapture_jpeg_unsupported = true;
                }
                Err(ProtocolError::Timeout(t)) => return Err(ProtocolError::Timeout(t)),
                Err(err) => {
                    debug!("on-device JPEG screenshot failed ({err}); caching PNG fallback");
                    self.screencapture_jpeg_unsupported = true;
                }
            }
        }
        let bytes = self.take_screenshot_on_cached_client(false).await?;
        normalize_png_16bit_to_8bit_async(bytes).await
    }

    /// List installed applications via CoreDevice `AppServiceClient` (streaming with non-streaming fallback).
    pub async fn list_apps(
        &mut self,
        include_hidden: bool,
        include_internal: bool,
        query: Option<&str>,
    ) -> ProtocolResult<Vec<AppInfoEntry>> {
        let timeout = self.io_timeout;
        let item_timeout = timeout.min(Duration::from_secs(DEFAULT_STREAM_ITEM_TIMEOUT_SECS));
        let deadline = tokio::time::Instant::now() + timeout;

        let mut client: AppServiceClient<Box<dyn idevice::ReadWrite + 'static>> = self
            .tunnel
            .connect_service_with_timeout(&mut self.handshake, timeout)
            .await?;

        let stream_remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        if stream_remaining.is_zero() {
            return Err(ProtocolError::Timeout(format!(
                "list_apps timed out after {:.1}s",
                timeout.as_secs_f64()
            )));
        }

        let raw = match collect_stream_with_timeouts(
            client.stream_apps(true, true, include_hidden, include_internal, true),
            item_timeout.min(stream_remaining),
            stream_remaining,
            "list_apps(stream_apps)",
        )
        .await?
        {
            StreamCollectOutcome::Complete(items) if !items.is_empty() => items,
            StreamCollectOutcome::Complete(_) => {
                let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
                if rem.is_zero() {
                    return Err(ProtocolError::Timeout(format!(
                        "list_apps(fallback) timed out after {:.1}s",
                        timeout.as_secs_f64()
                    )));
                }
                with_io_timeout(rem, "list_apps(fallback)", async {
                    let mut fallback_client: AppServiceClient<
                        Box<dyn idevice::ReadWrite + 'static>,
                    > = self
                        .tunnel
                        .connect_service_with_timeout(&mut self.handshake, rem)
                        .await?;
                    fallback_client
                        .list_apps(true, true, include_hidden, include_internal, true)
                        .await
                        .map_err(ProtocolError::Idevice)
                })
                .await?
            }
            StreamCollectOutcome::StreamError(err) => {
                debug!("stream_apps ended with error ({err}); falling back to list_apps");
                let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
                if rem.is_zero() {
                    return Err(ProtocolError::Timeout(format!(
                        "list_apps(fallback) timed out after {:.1}s",
                        timeout.as_secs_f64()
                    )));
                }
                with_io_timeout(rem, "list_apps(fallback)", async {
                    let mut fallback_client: AppServiceClient<
                        Box<dyn idevice::ReadWrite + 'static>,
                    > = self
                        .tunnel
                        .connect_service_with_timeout(&mut self.handshake, rem)
                        .await?;
                    fallback_client
                        .list_apps(true, true, include_hidden, include_internal, true)
                        .await
                        .map_err(ProtocolError::Idevice)
                })
                .await?
            }
        };
        let q = query.map(|s| s.trim().to_ascii_lowercase());
        let mut out: Vec<AppInfoEntry> = raw
            .into_iter()
            .map(|a| AppInfoEntry {
                bundle_id: a.bundle_identifier,
                name: a.name,
                version: a.version,
                bundle_version: a.bundle_version,
                is_removable: a.is_removable,
                is_first_party: a.is_first_party,
                is_developer_app: a.is_developer_app,
                is_hidden: a.is_hidden,
                is_internal: a.is_internal,
            })
            .filter(|a| match &q {
                Some(pat) if !pat.is_empty() => {
                    a.bundle_id.to_ascii_lowercase().contains(pat)
                        || a.name.to_ascii_lowercase().contains(pat)
                }
                _ => true,
            })
            .collect();
        out.sort_by_key(|a| a.name.to_lowercase());
        Ok(out)
    }

    /// Launch an application by bundle identifier.
    ///
    /// On iOS 27.2.1, `launch_application(..., kill_existing = true)` can hit a CoreDevice race
    /// (`CoreDeviceError 10004`: `"The process identifier of the launched application could not be
    /// determined. It may have already terminated."`) immediately after killing the prior process.
    /// When that happens with `kill_existing == true`, this waits briefly for process teardown and
    /// retries once with `kill_existing = false`.
    pub async fn launch_app(
        &mut self,
        bundle_id: &str,
        arguments: &[String],
        kill_existing: bool,
        environment: Option<&HashMap<String, String>>,
    ) -> ProtocolResult<u32> {
        self.ensure_unlocked("launch_app").await?;
        let timeout = self.io_timeout;
        let arg_refs: Vec<&str> = arguments.iter().map(String::as_str).collect();
        let env_dict = environment.map(|map| {
            let mut d = plist::Dictionary::new();
            for (k, v) in map {
                d.insert(k.clone(), plist::Value::String(v.clone()));
            }
            d
        });

        let mut app_client = self.app_service_client.take();
        let pid = {
            struct LiveLaunchAttempt<'a> {
                tunnel: &'a mut TunnelTransport,
                handshake: &'a mut RsdHandshake,
                cached_client:
                    &'a mut Option<AppServiceClient<Box<dyn idevice::ReadWrite + 'static>>>,
                timeout: Duration,
                bundle_id: &'a str,
                arg_refs: &'a [&'a str],
                env_dict: Option<plist::Dictionary>,
            }

            impl LaunchAppAttempt for LiveLaunchAttempt<'_> {
                async fn try_launch(&mut self, kill_existing: bool) -> ProtocolResult<u32> {
                    let op = if kill_existing {
                        "launch_app(kill_existing=true)"
                    } else {
                        "launch_app"
                    };
                    let res = with_io_timeout(self.timeout, op, async {
                        if self.cached_client.is_none() {
                            let client: AppServiceClient<Box<dyn idevice::ReadWrite + 'static>> =
                                self.tunnel
                                    .connect_service_with_timeout(self.handshake, self.timeout)
                                    .await?;
                            *self.cached_client = Some(client);
                        }
                        let client = self.cached_client.as_mut().unwrap();
                        let resp = client
                            .launch_application(
                                self.bundle_id,
                                self.arg_refs,
                                kill_existing,
                                false,
                                self.env_dict.clone(),
                                None,
                                None,
                            )
                            .await
                            .map_err(|err| map_launch_idevice_error(self.bundle_id, err))?;
                        Ok(resp.pid)
                    })
                    .await;
                    if res.is_err() {
                        *self.cached_client = None;
                    }
                    res
                }
            }

            let mut attempt = LiveLaunchAttempt {
                tunnel: &mut self.tunnel,
                handshake: &mut self.handshake,
                cached_client: &mut app_client,
                timeout,
                bundle_id,
                arg_refs: &arg_refs,
                env_dict,
            };
            launch_app_with_kill_existing_retry(
                &mut attempt,
                kill_existing,
                LAUNCH_KILL_EXISTING_RETRY_BACKOFF,
            )
            .await
        };
        self.app_service_client = app_client;

        let pid = match pid {
            Ok(pid) => pid,
            Err(ProtocolError::Timeout(message)) => {
                if self.locked_or_asleep().await {
                    return Err(ProtocolError::DeviceLocked {
                        operation: "launch_app".to_string(),
                    });
                }
                return Err(ProtocolError::Timeout(message));
            }
            Err(err) => return Err(err),
        };
        if let Some(ref mut gate) = self.hid_gate {
            gate.mark_needs_reverify();
        }
        self.invalidate_ax_cache().await;
        self.reset_transient_ax_cooldown();
        Ok(pid)
    }

    /// Terminate running processes belonging to `bundle_id` (SIGKILL).
    pub async fn terminate_app(&mut self, bundle_id: &str) -> ProtocolResult<Vec<u32>> {
        self.ensure_unlocked("terminate_app").await?;
        let timeout = self.io_timeout;
        // Resolve `bundle_id` -> exact installed `.app` path(s) via cached `stream_apps` first.
        // Many iOS apps have bundle directory names that do not match the last dot-segment of
        // their bundle identifier (e.g. `com.vivarepublica.cash` -> `Toss.app`, not `cash.app`).
        let now = std::time::Instant::now();
        let mut installed_bundle_paths: Vec<String> = self
            .process_bundle_cache
            .get_app_paths(now)
            .map(|entries| {
                entries
                    .iter()
                    .filter(|(_, bid)| bid.eq_ignore_ascii_case(bundle_id))
                    .map(|(path, _)| path.clone())
                    .collect()
            })
            .unwrap_or_default();
        if installed_bundle_paths.is_empty()
            && self.process_bundle_cache.get_app_paths(now).is_none()
        {
            let lookup_timeout = timeout.min(Duration::from_secs(4));
            if let Ok(mut app_client) = self
                .tunnel
                .connect_service_with_timeout::<AppServiceClient<Box<dyn idevice::ReadWrite + 'static>>>(
                    &mut self.handshake,
                    lookup_timeout,
                )
                .await
                && let Ok(StreamCollectOutcome::Complete(apps)) = collect_stream_with_timeouts(
                    app_client.stream_apps(false, true, true, true, true),
                    lookup_timeout,
                    lookup_timeout,
                    "terminate_app(stream_apps)",
                )
                .await
            {
                let paths: Vec<(String, String)> = apps
                    .into_iter()
                    .filter(|a| !a.path.is_empty() && !a.bundle_identifier.is_empty())
                    .map(|a| (a.path, a.bundle_identifier))
                    .collect();
                installed_bundle_paths = paths
                    .iter()
                    .filter(|(_, bid)| bid.eq_ignore_ascii_case(bundle_id))
                    .map(|(path, _)| path.clone())
                    .collect();
                self.process_bundle_cache.set_app_paths(paths, now);
            }
        }

        let res = with_io_timeout(timeout, "terminate_app", async {
            let client = self.ensure_app_service_client(timeout).await?;
            // `listprocesses` answers in milliseconds on a healthy build, and
            // on iOS builds where it is absent it stalls. Bound it separately so a
            // missing feature becomes a named 5s failure instead of a 20s hang
            // that looks like the tool is stuck.
            let procs = match with_io_timeout(PROCESS_LIST_TIMEOUT, "listprocesses", async {
                client.list_processes().await.map_err(ProtocolError::Idevice)
            })
            .await
            {
                Ok(procs) => procs,
                Err(ProtocolError::Timeout(_)) => {
                    return Err(ProtocolError::Unsupported(format!(
                        "terminate_app needs com.apple.coredevice.feature.listprocesses, which this \
                         iOS build did not answer for {bundle_id}. Relaunch the app instead \
                         (`launch --kill-existing`), or quit it on the iPhone."
                    )));
                }
                Err(err) => return Err(err),
            };
            let mut killed = Vec::new();
            for proc_tok in procs {
                let exe = proc_tok
                    .executable_url
                    .as_ref()
                    .map(|u| u.relative.as_str())
                    .unwrap_or("");
                if process_exe_matches_bundle(exe, bundle_id, &installed_bundle_paths)
                    && client.send_signal(proc_tok.pid, 9).await.is_ok()
                {
                    killed.push(proc_tok.pid);
                }
            }
            Ok(killed)
        })
        .await;
        if res.is_err() {
            self.app_service_client = None;
        }
        let killed = res?;
        if !killed.is_empty() {
            self.invalidate_ax_cache().await;
        }
        Ok(killed)
    }

    /// Best-effort map of running process IDs to iOS bundle identifiers via `AppServiceClient`.
    pub async fn resolve_process_bundle_ids(
        &mut self,
        pids: &[u32],
    ) -> ProtocolResult<std::collections::HashMap<u32, String>> {
        let mut resolved = std::collections::HashMap::new();
        if pids.is_empty() {
            return Ok(resolved);
        }
        let target_set: std::collections::HashSet<u32> = pids.iter().copied().collect();
        let proc_timeout = self.io_timeout.min(Duration::from_secs(6));
        let mut proc_client: AppServiceClient<Box<dyn idevice::ReadWrite + 'static>> = self
            .tunnel
            .connect_service_with_timeout(&mut self.handshake, proc_timeout)
            .await?;
        let procs = tokio::time::timeout(proc_timeout, proc_client.list_processes())
            .await
            .map_err(|_| ProtocolError::Timeout("list_processes timed out".into()))??;

        let mut remaining: Vec<(u32, String)> = Vec::new();
        for proc_tok in procs {
            if !target_set.contains(&proc_tok.pid) {
                continue;
            }
            let exe = proc_tok
                .executable_url
                .as_ref()
                .map(|u| u.relative.as_str())
                .unwrap_or("");
            if exe.is_empty() {
                continue;
            }
            if exe.contains("/SpringBoard.app/") || exe.ends_with("/SpringBoard") {
                resolved.insert(proc_tok.pid, "com.apple.springboard".to_string());
                continue;
            }
            remaining.push((proc_tok.pid, exe.to_string()));
        }
        if remaining.is_empty() {
            return Ok(resolved);
        }

        let app_timeout = self.io_timeout.min(Duration::from_secs(8));
        let mut app_client: AppServiceClient<Box<dyn idevice::ReadWrite + 'static>> = self
            .tunnel
            .connect_service_with_timeout(&mut self.handshake, app_timeout)
            .await?;
        let mut app_paths: Vec<(String, String)> = Vec::new();
        if let Ok(StreamCollectOutcome::Complete(apps)) = collect_stream_with_timeouts(
            app_client.stream_apps(false, true, true, true, true),
            app_timeout.min(Duration::from_secs(4)),
            app_timeout,
            "resolve_process_bundle_ids(stream_apps)",
        )
        .await
        {
            for a in apps {
                let bid = a.bundle_identifier.trim().to_string();
                let path = a.path.trim().trim_end_matches('/').to_string();
                if !bid.is_empty() && !path.is_empty() {
                    app_paths.push((path, bid));
                }
            }
        }
        app_paths.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

        for (pid, exe) in remaining {
            for (path, bid) in &app_paths {
                if exe.contains(path.as_str()) {
                    resolved.insert(pid, bid.clone());
                    break;
                }
            }
        }
        Ok(resolved)
    }

    /// Read SpringBoard home-screen icon layout (USB lockdown or Wi-Fi/RSD `springboardservices.shim.remote`),
    /// caching layouts per UDID and returning `stale_cache: true` when Wi-Fi-only fails.
    pub async fn icons_with_cache(&mut self) -> ProtocolResult<crate::types::IconLayoutResult> {
        let udid = self.udid.clone();
        let transport = self.transport_kind;
        let timeout = self.io_timeout;
        let usb_probe_timeout = (timeout / 2).min(Duration::from_secs(5));
        let live_res: ProtocolResult<Vec<IconEntry>> = with_io_timeout(timeout, "icons", async {
            let mut sb = if let Some(provider) = self.usb_provider.as_ref() {
                match tokio::time::timeout(
                    usb_probe_timeout,
                    SpringBoardServicesClient::connect(provider),
                )
                .await
                {
                    Ok(Ok(client)) => client,
                    Ok(Err(usb_err)) => {
                        debug!("USB SpringBoardServices connect failed ({usb_err}); falling back to RSD shim");
                        self.tunnel
                            .connect_service_with_timeout::<SpringBoardServicesClient>(
                                &mut self.handshake,
                                timeout,
                            )
                            .await?
                    }
                    Err(_) => {
                        debug!("USB SpringBoardServices connect timed out; falling back to RSD shim");
                        self.tunnel
                            .connect_service_with_timeout::<SpringBoardServicesClient>(
                                &mut self.handshake,
                                timeout,
                            )
                            .await?
                    }
                }
            } else {
                self.tunnel
                    .connect_service_with_timeout::<SpringBoardServicesClient>(
                        &mut self.handshake,
                        timeout,
                    )
                    .await?
            };
            let val = sb.get_icon_state(Some("2")).await?;
            Ok(parse_springboard_icon_state(&plist_to_json(&val)))
        })
        .await;

        match live_res {
            Ok(icons) => {
                let _ = crate::types::save_icon_cache(&udid, transport, &icons);
                Ok(crate::types::IconLayoutResult {
                    icons,
                    stale_cache: false,
                    cached_at: None,
                    source: format!("springboard_{}", transport.as_str()),
                })
            }
            Err(err) => {
                if self.usb_provider.is_none() {
                    if let Some(cached) = crate::types::load_icon_cache(&udid) {
                        warn!(
                            "Wi-Fi-only SpringBoard icon query failed ({err}); returning cached layout for {udid} from {}",
                            cached.captured_at
                        );
                        return Ok(crate::types::IconLayoutResult {
                            icons: cached.icons,
                            stale_cache: true,
                            cached_at: Some(cached.captured_at),
                            source: "cached_usb_icons".to_owned(),
                        });
                    }
                }
                Err(err)
            }
        }
    }

    /// Read SpringBoard home-screen icon layout (USB lockdown or Wi-Fi/RSD `springboardservices.shim.remote`).
    pub async fn icons(&mut self) -> ProtocolResult<Vec<IconEntry>> {
        self.icons_with_cache().await.map(|r| r.icons)
    }

    /// Rotate device orientation via CoreDevice `OrientationServiceClient`.
    pub async fn rotate(&mut self, direction: &str) -> ProtocolResult<String> {
        let dir = match direction.trim().to_ascii_lowercase().as_str() {
            "left" | "ccw" => RotationDirection::Left,
            "right" | "cw" => RotationDirection::Right,
            other => {
                return Err(ProtocolError::InvalidArgument(format!(
                    "invalid rotate direction {other:?}; expected 'left' or 'right'"
                )));
            }
        };
        let timeout = self.io_timeout;
        let orientation_str = with_io_timeout(timeout, "rotate", async {
            let mut client: OrientationServiceClient<Box<dyn idevice::ReadWrite + 'static>> = self
                .tunnel
                .connect_service_with_timeout(&mut self.handshake, timeout)
                .await?;
            let state = client.rotate(dir).await?;
            Ok(format!("{:?}", state.orientation))
        })
        .await?;
        let _ = self.geometry_fence.on_geometry_changed();
        self.invalidate_ax_cache().await;
        Ok(orientation_str)
    }

    async fn invalidate_ax_cache(&self) {
        if let Some(ref conn) = self.ax_conn {
            conn.invalidate_cache().await;
        }
    }

    /// Ensure CoreDevice `DisplayService` auth gate is open before UniversalHID touch/keyboard.
    ///
    /// On iOS 27+, `dtuhidd` drops `UniversalHidServiceClient` touch reports unless a
    /// `DisplayService` media stream is active. Opens in **audio-only** mode by default so iOS
    /// keeps `UIScreen.main.isCaptured == false` (avoiding screen-recording overlays in apps
    /// that monitor screen capture), falling back to video only on CoreDevice error `9022` (or when
    /// `AGENT_IPHONE_HID_VIDEO_GATE=1` is explicitly set). Calling `sleep_hid_and_display()` tears
    /// this gate down cleanly so the iOS software keyboard & Camera restore immediately.
    ///
    /// Also verifies that an existing `hid_gate` has not silently died on the device (for example
    /// after Face ID, App Store install sheets, Camera permissions, or AVAudioSession
    /// interruptions) and reopens it alongside a fresh `UniversalHidServiceClient` when stale.
    /// Ensure the `DisplayService` HID authorization gate is active before any HID gesture.
    ///
    /// Propagates fatal tunnel/socket errors (`device socket io failed`, `BrokenPipe`, etc.) so
    /// the backend can safely evict and reconnect a dead idle Wi-Fi tunnel BEFORE any touch
    /// report is transmitted (`NoEffect`), avoiding 22 s stalls and failed first swipes after
    /// `idle_stream` teardown.
    pub async fn warm_hid_gate(&mut self) -> ProtocolResult<()> {
        self.ensure_hid_gate_inner().await
    }

    async fn ensure_hid_gate(&mut self) {
        let _ = self.ensure_hid_gate_inner().await;
    }

    async fn ensure_hid_gate_inner(&mut self) -> ProtocolResult<()> {
        if self.recording.is_some() {
            return Ok(());
        }
        if let Some(ref mut gate) = self.hid_gate {
            let still_alive = if !gate.is_alive() {
                false
            } else if gate.should_reverify(HID_GATE_REVERIFY_INTERVAL) {
                gate.check_server_stream_alive(HID_GATE_REVERIFY_TIMEOUT)
                    .await
            } else {
                true
            };
            if still_alive {
                return Ok(());
            }
            warn!("existing DisplayService HID auth gate is stale/inactive; reopening");
            if let Some(dead_gate) = self.hid_gate.take() {
                let _ = tokio::time::timeout(Duration::from_secs(3), dead_gate.stop()).await;
            }
            self.reset_hid_client();
        }
        let gate_timeout = self.io_timeout.min(Duration::from_secs(10));
        let mode = default_hid_gate_stream_mode();
        let display_id = self.resolved_display_id();
        if let TunnelTransport::Adapter(ref mut adapter) = self.tunnel {
            match start_screen_media_stream_with_mode(
                adapter,
                &mut self.handshake,
                display_id,
                gate_timeout,
                mode,
            )
            .await
            {
                Ok(stream) => {
                    self.hid_gate = Some(
                        HidAuthGate::from_stream_with_policy(stream, self.warmup_policy).await,
                    );
                }
                Err(err) if is_coredevice_error_9022(&err.to_string()) => {
                    warn!(
                        "ensure_hid_gate hit CoreDevice 9022 ({err}); reaping orphaned DisplayService streams selectively before retrying"
                    );
                    let stop_timeout = self.io_timeout.min(Duration::from_secs(4));
                    let reaped =
                        reap_orphaned_display_streams(adapter, &self.handshake, stop_timeout)
                            .await
                            .unwrap_or(0);
                    if reaped == 0
                        && let Ok(mut disp) = self
                            .tunnel
                            .connect_service_with_timeout::<DisplayServiceClient<Box<dyn idevice::ReadWrite + 'static>>>(
                                &mut self.handshake,
                                stop_timeout,
                            )
                            .await
                    {
                        let _ = tokio::time::timeout(stop_timeout, disp.stop_media_stream()).await;
                    }
                    tokio::time::sleep(Duration::from_millis(150)).await;
                    if let TunnelTransport::Adapter(ref mut adapter) = self.tunnel {
                        match start_screen_media_stream_with_mode(
                            adapter,
                            &mut self.handshake,
                            display_id,
                            gate_timeout,
                            mode,
                        )
                        .await
                        {
                            Ok(stream) => {
                                self.hid_gate = Some(
                                    HidAuthGate::from_stream_with_policy(
                                        stream,
                                        self.warmup_policy,
                                    )
                                    .await,
                                );
                            }
                            Err(retry_err) => {
                                if is_fatal_hid_gate_socket_error(&retry_err) {
                                    return Err(retry_err);
                                }
                                warn!(
                                    "ensure_hid_gate retry failed ({retry_err}); proceeding without active DisplayService auth gate (dtuhidd may drop touches)"
                                );
                            }
                        }
                    }
                }
                Err(err) => {
                    if is_fatal_hid_gate_socket_error(&err) {
                        return Err(err);
                    }
                    warn!(
                        "ensure_hid_gate failed ({err}); proceeding without active DisplayService auth gate (dtuhidd may drop touches)"
                    );
                }
            }
        }
        Ok(())
    }

    fn reset_hid_client(&mut self) {
        self.hid_client = None;
        self.touch_primed = false;
        if matches!(
            self.active_touch_contacts,
            Some(ActiveTouchContacts::Single(_, _) | ActiveTouchContacts::Multi(_))
        ) {
            self.active_touch_contacts = None;
        }
    }

    fn reset_indigo_hid_client(&mut self) {
        self.indigo_hid_client = None;
        if matches!(
            self.active_touch_contacts,
            Some(ActiveTouchContacts::IndigoSingle(_, _) | ActiveTouchContacts::IndigoDual(_, _))
        ) {
            self.active_touch_contacts = None;
        }
    }

    fn resolved_touch_transport(&self) -> (TouchTransport, TouchTransport) {
        let requested = default_touch_transport();
        let indigo_available = self
            .handshake
            .services
            .contains_key(INDIGO_HID_SERVICE_NAME);
        (
            requested,
            resolve_touch_transport_with_indigo_available(requested, indigo_available),
        )
    }

    /// Auto-lift any stale touch contacts left down by a previously interrupted or errored gesture
    /// before starting a new touch sequence or tearing down HID.
    async fn auto_lift_stale_contacts(&mut self) {
        let Some(stale) = self.active_touch_contacts.take() else {
            return;
        };
        let lift_timeout = self.io_timeout.min(Duration::from_secs(2));
        match stale {
            ActiveTouchContacts::Single(x, y) => {
                let Some(ref mut hid) = self.hid_client else {
                    return;
                };
                debug!("auto-lifting stale single-touch contact at ({x}, {y})");
                let _ = tokio::time::timeout(
                    lift_timeout,
                    hid.send_touchscreen(TOUCHSCREEN_STATE_RELEASE, x, y, None),
                )
                .await;
            }
            ActiveTouchContacts::Multi(mut contacts) => {
                let Some(ref mut hid) = self.hid_client else {
                    return;
                };
                debug!(
                    "auto-lifting {} stale multitouch contact(s)",
                    contacts.len()
                );
                for c in &mut contacts {
                    c.touching = false;
                }
                let _ =
                    tokio::time::timeout(lift_timeout, hid.send_multitouch(&contacts, None)).await;
            }
            ActiveTouchContacts::IndigoSingle(nx, ny) => {
                let Some(ref mut indigo) = self.indigo_hid_client else {
                    return;
                };
                debug!("auto-lifting stale Indigo digitizer contact at ({nx:.4}, {ny:.4})");
                let _ = tokio::time::timeout(
                    lift_timeout,
                    indigo.send_digitizer(
                        (nx, ny),
                        None,
                        DigitizerEventType::End,
                        DigitizerEdge::None,
                        DigitizerTarget::MainScreen,
                    ),
                )
                .await;
            }
            ActiveTouchContacts::IndigoDual(p1, p2) => {
                let Some(ref mut indigo) = self.indigo_hid_client else {
                    return;
                };
                debug!(
                    "auto-lifting stale Indigo dual digitizer contacts at ({:.4}, {:.4}) / ({:.4}, {:.4})",
                    p1.0, p1.1, p2.0, p2.1
                );
                let _ = tokio::time::timeout(
                    lift_timeout,
                    indigo.send_digitizer(
                        p1,
                        Some(p2),
                        DigitizerEventType::End,
                        DigitizerEdge::None,
                        DigitizerTarget::MainScreen,
                    ),
                )
                .await;
            }
        }
    }

    async fn ensure_hid_client(
        &mut self,
    ) -> ProtocolResult<&mut UniversalHidServiceClient<Box<dyn idevice::ReadWrite + 'static>>> {
        self.sync_supervisor_invalidation();
        if self.hid_client.is_none() {
            let timeout = self.io_timeout;
            let mut hid: UniversalHidServiceClient<Box<dyn idevice::ReadWrite + 'static>> = self
                .tunnel
                .connect_service_with_timeout(&mut self.handshake, timeout)
                .await?;
            // Prime newly opened digitizer channel with a neutral (65535, 65535) release report
            // so `dtuhidd` starts with a clean zero-contact state.
            let _ = hid
                .send_touchscreen(
                    TOUCHSCREEN_STATE_RELEASE,
                    TOUCH_PRIMER_COORD,
                    TOUCH_PRIMER_COORD,
                    None,
                )
                .await;
            self.hid_client = Some(hid);
            self.touch_primed = true;
        }
        Ok(self.hid_client.as_mut().unwrap())
    }

    async fn send_tap_pulse(
        hid: &mut UniversalHidServiceClient<Box<dyn idevice::ReadWrite + 'static>>,
        hx: u16,
        hy: u16,
        dwell: Duration,
    ) -> ProtocolResult<()> {
        hid.send_touchscreen(TOUCHSCREEN_STATE_CONTACT, hx, hy, None)
            .await?;
        tokio::time::sleep(dwell).await;
        hid.send_touchscreen(TOUCHSCREEN_STATE_RELEASE, hx, hy, None)
            .await?;
        Ok(())
    }

    async fn send_indigo_tap_pulse(
        indigo: &mut IndigoHidClient<Box<dyn idevice::ReadWrite + 'static>>,
        nx: f64,
        ny: f64,
        dwell: Duration,
    ) -> ProtocolResult<()> {
        indigo
            .send_digitizer(
                (nx, ny),
                None,
                DigitizerEventType::Start,
                DigitizerEdge::None,
                DigitizerTarget::MainScreen,
            )
            .await?;
        tokio::time::sleep(dwell).await;
        indigo
            .send_digitizer(
                (nx, ny),
                None,
                DigitizerEventType::End,
                DigitizerEdge::None,
                DigitizerTarget::MainScreen,
            )
            .await?;
        Ok(())
    }

    async fn hid_tap_with_hold_indigo(
        &mut self,
        hx: u16,
        hy: u16,
        dwell: Duration,
    ) -> ProtocolResult<()> {
        let (nx, ny) = hid_u16_to_indigo_normalized(hx, hy);
        let timeout = self.io_timeout + dwell;
        self.active_touch_contacts = Some(ActiveTouchContacts::IndigoSingle(nx, ny));
        let first_attempt = with_io_timeout(timeout, "hid_tap(indigo)", async {
            let indigo = self.ensure_indigo_hid_client(timeout).await?;
            Self::send_indigo_tap_pulse(indigo, nx, ny, dwell).await
        })
        .await;
        if let Err(err) = first_attempt {
            self.auto_lift_stale_contacts().await;
            self.reset_indigo_hid_client();
            if matches!(err, ProtocolError::Timeout(_)) {
                return Err(err);
            }
            debug!("persistent IndigoHID tap failed ({err}); reconnecting once");
            self.active_touch_contacts = Some(ActiveTouchContacts::IndigoSingle(nx, ny));
            let retry = with_io_timeout(timeout, "hid_tap(indigo_retry)", async {
                let indigo = self.ensure_indigo_hid_client(timeout).await?;
                Self::send_indigo_tap_pulse(indigo, nx, ny, dwell).await
            })
            .await;
            if let Err(retry_err) = retry {
                self.auto_lift_stale_contacts().await;
                self.reset_indigo_hid_client();
                return Err(retry_err);
            }
        }
        self.active_touch_contacts = None;
        tokio::time::sleep(INDIGO_POST_RELEASE_SETTLE).await;
        self.invalidate_ax_cache().await;
        Ok(())
    }

    /// Tap a touchscreen point in 16-bit HID coordinates `(0..65535)` with the reliable default dwell
    /// (`DEFAULT_TAP_HOLD_SECS = 0.1s` for iOS 27 Liquid Glass UI).
    pub async fn hid_tap(&mut self, hx: u16, hy: u16) -> ProtocolResult<()> {
        self.hid_tap_with_hold(hx, hy, DEFAULT_TAP_HOLD_SECS).await
    }

    /// Tap a touchscreen point in 16-bit HID coordinates `(0..65535)` with an explicit dwell duration.
    ///
    /// Uses `IndigoHidClient::send_digitizer` (normalized `[0.0..=1.0]` coordinates) by default
    /// when advertised in RSD — ensuring compatibility with apps that filter raw external
    /// `UniversalHID` (`service_id = 257`) reports — with automatic fallback to
    /// `UniversalHidServiceClient` (or explicit override via `AGENT_IPHONE_TOUCH_TRANSPORT`).
    pub async fn hid_tap_with_hold(
        &mut self,
        hx: u16,
        hy: u16,
        hold_secs: f64,
    ) -> ProtocolResult<()> {
        self.ensure_hid_gate().await;
        self.auto_lift_stale_contacts().await;
        let dwell = Duration::from_secs_f64(sanitize_tap_hold_secs(Some(hold_secs)));
        let (requested, effective) = self.resolved_touch_transport();
        if effective == TouchTransport::Indigo {
            match self.hid_tap_with_hold_indigo(hx, hy, dwell).await {
                Ok(()) => return Ok(()),
                Err(err)
                    if requested == TouchTransport::Auto
                        && !matches!(err, ProtocolError::Timeout(_)) =>
                {
                    warn!(
                        "IndigoHID digitizer tap failed ({err}); falling back to UniversalHID touchscreen"
                    );
                }
                Err(err) => return Err(err),
            }
        }
        let timeout = self.io_timeout + dwell;
        self.active_touch_contacts = Some(ActiveTouchContacts::Single(hx, hy));
        let first_attempt = with_io_timeout(timeout, "hid_tap", async {
            let hid = self.ensure_hid_client().await?;
            Self::send_tap_pulse(hid, hx, hy, dwell).await
        })
        .await;
        if let Err(err) = first_attempt {
            self.auto_lift_stale_contacts().await;
            self.reset_hid_client();
            if matches!(err, ProtocolError::Timeout(_)) {
                return Err(err);
            }
            debug!("persistent UniversalHID tap failed ({err}); reconnecting once");
            self.active_touch_contacts = Some(ActiveTouchContacts::Single(hx, hy));
            let retry = with_io_timeout(timeout, "hid_tap(retry)", async {
                let hid = self.ensure_hid_client().await?;
                Self::send_tap_pulse(hid, hx, hy, dwell).await
            })
            .await;
            if let Err(retry_err) = retry {
                self.auto_lift_stale_contacts().await;
                self.reset_hid_client();
                return Err(retry_err);
            }
        }
        self.active_touch_contacts = None;
        tokio::time::sleep(TOUCH_POST_RELEASE_SETTLE).await;
        self.invalidate_ax_cache().await;
        Ok(())
    }

    async fn hid_double_tap_indigo(&mut self, hx: u16, hy: u16) -> ProtocolResult<()> {
        let (nx, ny) = hid_u16_to_indigo_normalized(hx, hy);
        let timeout = self.io_timeout;
        self.active_touch_contacts = Some(ActiveTouchContacts::IndigoSingle(nx, ny));
        let first_attempt = with_io_timeout(timeout, "hid_double_tap(indigo)", async {
            let indigo = self.ensure_indigo_hid_client(timeout).await?;
            Self::send_indigo_tap_pulse(indigo, nx, ny, DEFAULT_DOUBLE_TAP_HOLD).await?;
            tokio::time::sleep(Duration::from_millis(80)).await;
            Self::send_indigo_tap_pulse(indigo, nx, ny, DEFAULT_DOUBLE_TAP_HOLD).await
        })
        .await;
        if let Err(err) = first_attempt {
            self.auto_lift_stale_contacts().await;
            self.reset_indigo_hid_client();
            if matches!(err, ProtocolError::Timeout(_)) {
                return Err(err);
            }
            debug!("persistent IndigoHID double_tap failed ({err}); reconnecting once");
            self.active_touch_contacts = Some(ActiveTouchContacts::IndigoSingle(nx, ny));
            let retry = with_io_timeout(timeout, "hid_double_tap(indigo_retry)", async {
                let indigo = self.ensure_indigo_hid_client(timeout).await?;
                Self::send_indigo_tap_pulse(indigo, nx, ny, DEFAULT_DOUBLE_TAP_HOLD).await?;
                tokio::time::sleep(Duration::from_millis(80)).await;
                Self::send_indigo_tap_pulse(indigo, nx, ny, DEFAULT_DOUBLE_TAP_HOLD).await
            })
            .await;
            if let Err(retry_err) = retry {
                self.auto_lift_stale_contacts().await;
                self.reset_indigo_hid_client();
                return Err(retry_err);
            }
        }
        self.active_touch_contacts = None;
        tokio::time::sleep(INDIGO_POST_RELEASE_SETTLE).await;
        self.invalidate_ax_cache().await;
        Ok(())
    }

    /// Double-tap a touchscreen point in 16-bit HID coordinates.
    pub async fn hid_double_tap(&mut self, hx: u16, hy: u16) -> ProtocolResult<()> {
        self.ensure_hid_gate().await;
        self.auto_lift_stale_contacts().await;
        let (requested, effective) = self.resolved_touch_transport();
        if effective == TouchTransport::Indigo {
            match self.hid_double_tap_indigo(hx, hy).await {
                Ok(()) => return Ok(()),
                Err(err)
                    if requested == TouchTransport::Auto
                        && !matches!(err, ProtocolError::Timeout(_)) =>
                {
                    warn!(
                        "IndigoHID digitizer double_tap failed ({err}); falling back to UniversalHID touchscreen"
                    );
                }
                Err(err) => return Err(err),
            }
        }
        let timeout = self.io_timeout;
        self.active_touch_contacts = Some(ActiveTouchContacts::Single(hx, hy));
        let first_attempt = with_io_timeout(timeout, "hid_double_tap", async {
            let hid = self.ensure_hid_client().await?;
            Self::send_tap_pulse(hid, hx, hy, DEFAULT_DOUBLE_TAP_HOLD).await?;
            tokio::time::sleep(Duration::from_millis(80)).await;
            Self::send_tap_pulse(hid, hx, hy, DEFAULT_DOUBLE_TAP_HOLD).await
        })
        .await;
        if let Err(err) = first_attempt {
            self.auto_lift_stale_contacts().await;
            self.reset_hid_client();
            if matches!(err, ProtocolError::Timeout(_)) {
                return Err(err);
            }
            debug!("persistent UniversalHID double_tap failed ({err}); reconnecting once");
            self.active_touch_contacts = Some(ActiveTouchContacts::Single(hx, hy));
            let retry = with_io_timeout(timeout, "hid_double_tap(retry)", async {
                let hid = self.ensure_hid_client().await?;
                Self::send_tap_pulse(hid, hx, hy, DEFAULT_DOUBLE_TAP_HOLD).await?;
                tokio::time::sleep(Duration::from_millis(80)).await;
                Self::send_tap_pulse(hid, hx, hy, DEFAULT_DOUBLE_TAP_HOLD).await
            })
            .await;
            if let Err(retry_err) = retry {
                self.auto_lift_stale_contacts().await;
                self.reset_hid_client();
                return Err(retry_err);
            }
        }
        self.active_touch_contacts = None;
        tokio::time::sleep(TOUCH_POST_RELEASE_SETTLE).await;
        self.invalidate_ax_cache().await;
        Ok(())
    }

    /// Long-press a touchscreen point in 16-bit HID coordinates for `hold_secs`.
    pub async fn hid_long_press(&mut self, hx: u16, hy: u16, hold_secs: f64) -> ProtocolResult<()> {
        let clamped = if hold_secs.is_finite() {
            hold_secs.clamp(0.1, 15.0)
        } else {
            0.8
        };
        self.hid_tap_with_hold(hx, hy, clamped).await
    }

    async fn send_drag_frames(
        hid: &mut UniversalHidServiceClient<Box<dyn idevice::ReadWrite + 'static>>,
        x1: u16,
        y1: u16,
        x2: u16,
        y2: u16,
        duration_secs: f64,
        steps: usize,
    ) -> ProtocolResult<()> {
        let trajectory = plan_drag_trajectory(x1, y1, x2, y2, steps);
        let step_count = trajectory.len().saturating_sub(1).max(1);
        let delay_ms = ((duration_secs.max(0.05) * 1000.0) / step_count as f64).round() as u64;
        for &(cx, cy) in &trajectory {
            hid.send_touchscreen(TOUCHSCREEN_STATE_CONTACT, cx, cy, None)
                .await?;
            tokio::time::sleep(Duration::from_millis(delay_ms.max(4))).await;
        }
        // Hold briefly at destination after ease-out deceleration so UIScrollView settles without
        // unwanted high-velocity fling overshoot.
        tokio::time::sleep(DRAG_RELEASE_SETTLE).await;
        hid.send_touchscreen(TOUCHSCREEN_STATE_RELEASE, x2, y2, None)
            .await?;
        Ok(())
    }

    async fn send_indigo_drag_frames(
        indigo: &mut IndigoHidClient<Box<dyn idevice::ReadWrite + 'static>>,
        x1: u16,
        y1: u16,
        x2: u16,
        y2: u16,
        duration_secs: f64,
        steps: usize,
    ) -> ProtocolResult<()> {
        let trajectory = plan_drag_trajectory(x1, y1, x2, y2, steps);
        let step_count = trajectory.len().saturating_sub(1).max(1);
        let delay_ms = ((duration_secs.max(0.05) * 1000.0) / step_count as f64).round() as u64;
        for (idx, &(cx, cy)) in trajectory.iter().enumerate() {
            let pt = hid_u16_to_indigo_normalized(cx, cy);
            let ev = if idx == 0 {
                DigitizerEventType::Start
            } else {
                DigitizerEventType::Position
            };
            indigo
                .send_digitizer(
                    pt,
                    None,
                    ev,
                    DigitizerEdge::None,
                    DigitizerTarget::MainScreen,
                )
                .await?;
            tokio::time::sleep(Duration::from_millis(delay_ms.max(4))).await;
        }
        tokio::time::sleep(DRAG_RELEASE_SETTLE).await;
        let end_pt = hid_u16_to_indigo_normalized(x2, y2);
        indigo
            .send_digitizer(
                end_pt,
                None,
                DigitizerEventType::End,
                DigitizerEdge::None,
                DigitizerTarget::MainScreen,
            )
            .await?;
        Ok(())
    }

    async fn hid_drag_indigo(
        &mut self,
        x1: u16,
        y1: u16,
        x2: u16,
        y2: u16,
        clamped_duration: f64,
        steps: usize,
    ) -> ProtocolResult<()> {
        let end_pt = hid_u16_to_indigo_normalized(x2, y2);
        let extra = Duration::from_secs_f64(clamped_duration);
        let timeout = self.io_timeout + extra;
        self.active_touch_contacts = Some(ActiveTouchContacts::IndigoSingle(end_pt.0, end_pt.1));
        let first_attempt = with_io_timeout(timeout, "hid_drag(indigo)", async {
            let indigo = self.ensure_indigo_hid_client(timeout).await?;
            Self::send_indigo_drag_frames(indigo, x1, y1, x2, y2, clamped_duration, steps).await
        })
        .await;
        if let Err(err) = first_attempt {
            self.auto_lift_stale_contacts().await;
            self.reset_indigo_hid_client();
            if matches!(err, ProtocolError::Timeout(_)) {
                return Err(err);
            }
            debug!("persistent IndigoHID drag failed ({err}); reconnecting once");
            self.active_touch_contacts =
                Some(ActiveTouchContacts::IndigoSingle(end_pt.0, end_pt.1));
            let retry = with_io_timeout(timeout, "hid_drag(indigo_retry)", async {
                let indigo = self.ensure_indigo_hid_client(timeout).await?;
                Self::send_indigo_drag_frames(indigo, x1, y1, x2, y2, clamped_duration, steps).await
            })
            .await;
            if let Err(retry_err) = retry {
                self.auto_lift_stale_contacts().await;
                self.reset_indigo_hid_client();
                return Err(retry_err);
            }
        }
        self.active_touch_contacts = None;
        tokio::time::sleep(INDIGO_POST_RELEASE_SETTLE).await;
        self.invalidate_ax_cache().await;
        Ok(())
    }

    /// Drag/swipe from `(x1, y1)` to `(x2, y2)` in 16-bit HID coordinates.
    pub async fn hid_drag(
        &mut self,
        x1: u16,
        y1: u16,
        x2: u16,
        y2: u16,
        duration_secs: f64,
        steps: usize,
    ) -> ProtocolResult<()> {
        self.ensure_hid_gate().await;
        self.auto_lift_stale_contacts().await;
        let clamped_duration = if duration_secs.is_finite() {
            duration_secs.clamp(0.0, 30.0)
        } else {
            0.3
        };
        let (requested, effective) = self.resolved_touch_transport();
        if effective == TouchTransport::Indigo {
            match self
                .hid_drag_indigo(x1, y1, x2, y2, clamped_duration, steps)
                .await
            {
                Ok(()) => return Ok(()),
                Err(err)
                    if requested == TouchTransport::Auto
                        && !matches!(err, ProtocolError::Timeout(_)) =>
                {
                    warn!(
                        "IndigoHID digitizer drag failed ({err}); falling back to UniversalHID touchscreen"
                    );
                }
                Err(err) => return Err(err),
            }
        }
        let extra = Duration::from_secs_f64(clamped_duration);
        let timeout = self.io_timeout + extra;
        self.active_touch_contacts = Some(ActiveTouchContacts::Single(x2, y2));
        let first_attempt = with_io_timeout(timeout, "hid_drag", async {
            let hid = self.ensure_hid_client().await?;
            Self::send_drag_frames(hid, x1, y1, x2, y2, clamped_duration, steps).await
        })
        .await;
        if let Err(err) = first_attempt {
            self.auto_lift_stale_contacts().await;
            self.reset_hid_client();
            if matches!(err, ProtocolError::Timeout(_)) {
                return Err(err);
            }
            debug!("persistent UniversalHID drag failed ({err}); reconnecting once");
            self.active_touch_contacts = Some(ActiveTouchContacts::Single(x2, y2));
            let retry = with_io_timeout(timeout, "hid_drag(retry)", async {
                let hid = self.ensure_hid_client().await?;
                Self::send_drag_frames(hid, x1, y1, x2, y2, clamped_duration, steps).await
            })
            .await;
            if let Err(retry_err) = retry {
                self.auto_lift_stale_contacts().await;
                self.reset_hid_client();
                return Err(retry_err);
            }
        }
        self.active_touch_contacts = None;
        tokio::time::sleep(TOUCH_POST_RELEASE_SETTLE).await;
        self.invalidate_ax_cache().await;
        Ok(())
    }

    async fn send_stroke_frames(
        hid: &mut UniversalHidServiceClient<Box<dyn idevice::ReadWrite + 'static>>,
        trajectory: &[(u16, u16)],
        duration_secs: f64,
        micro_latch: bool,
        sent_any: &mut bool,
    ) -> ProtocolResult<()> {
        let Some((&(x0, y0), rest)) = trajectory.split_first() else {
            return Ok(());
        };
        // Land initial touch contact at the exact start coordinate.
        hid.send_touchscreen(TOUCHSCREEN_STATE_CONTACT, x0, y0, None)
            .await?;
        *sent_any = true;
        if micro_latch {
            // For compact micro-strokes (< 2200 HID units, e.g. 10-30 px glyphs), emit a
            // 4-frame (~64 ms) active on-path 1 px contact-latch pulse train so iOS
            // IOHIDEventSystem + PKDrawingGestureRecognizer commit touchesBegan before motion
            // begins, eliminating finger touch-slop clipping on opening bars ('S', 'F', '0', 'O').
            let (mx, my) = rest.iter().copied().find(|&p| p != (x0, y0)).map_or(
                (x0.saturating_add(1), y0),
                |(x1, y1)| {
                    let dx = f64::from(x1) - f64::from(x0);
                    let dy = f64::from(y1) - f64::from(y0);
                    let dist = (dx * dx + dy * dy).sqrt();
                    let step = 32.0f64.min(dist * 0.5).max(1.0);
                    let nx = (f64::from(x0) + dx / dist * step)
                        .round()
                        .clamp(0.0, 65535.0) as u16;
                    let ny = (f64::from(y0) + dy / dist * step)
                        .round()
                        .clamp(0.0, 65535.0) as u16;
                    if (nx, ny) == (x0, y0) {
                        (x0.saturating_add(1), y0)
                    } else {
                        (nx, ny)
                    }
                },
            );
            for &(px, py) in &[(mx, my), (x0, y0), (mx, my), (x0, y0)] {
                tokio::time::sleep(Duration::from_millis(16)).await;
                hid.send_touchscreen(TOUCHSCREEN_STATE_CONTACT, px, py, None)
                    .await?;
            }
            tokio::time::sleep(Duration::from_millis(16)).await;
        } else {
            let anchor_ms = if trajectory.len() <= 4 { 10 } else { 16 };
            tokio::time::sleep(Duration::from_millis(anchor_ms)).await;
        }
        if !rest.is_empty() {
            let step_count = rest.len() as f64;
            let total_dur = Duration::from_secs_f64(duration_secs.max(0.04));
            let started = tokio::time::Instant::now();
            for (idx, &(cx, cy)) in rest.iter().enumerate() {
                let target_t = started + total_dur.mul_f64((idx + 1) as f64 / step_count);
                let now = tokio::time::Instant::now();
                if target_t > now {
                    tokio::time::sleep(target_t - now).await;
                }
                hid.send_touchscreen(TOUCHSCREEN_STATE_CONTACT, cx, cy, None)
                    .await?;
            }
        }
        let &(lx, ly) = trajectory.last().unwrap();
        if micro_latch {
            // Emit a 2-frame (~32 ms) active stationary tail-anchor at the exact final coordinate
            // so PencilKit's velocity/smoothing buffer flushes all the way to (lx, ly) before lift,
            // eliminating right-end tail clipping on tiny open curves ('ω' mouths, fine line art).
            for _ in 0..2 {
                tokio::time::sleep(Duration::from_millis(16)).await;
                hid.send_touchscreen(TOUCHSCREEN_STATE_CONTACT, lx, ly, None)
                    .await?;
            }
            tokio::time::sleep(Duration::from_millis(16)).await;
        } else {
            // Brief tail settle so PencilKit / UIKit commits the final stroke tip before lift.
            let tail_settle_ms = if duration_secs <= 0.08 { 10 } else { 16 };
            tokio::time::sleep(Duration::from_millis(tail_settle_ms)).await;
        }
        hid.send_touchscreen(TOUCHSCREEN_STATE_RELEASE, lx, ly, None)
            .await?;
        Ok(())
    }

    /// Trace a continuous multi-point polyline stroke in 16-bit HID coordinates without lifting
    /// contact between waypoints (ideal for PencilKit / Apple Freeform drawing & smooth curves).
    pub async fn hid_stroke(
        &mut self,
        points: &[(u16, u16)],
        duration_secs: f64,
        samples: Option<usize>,
    ) -> ProtocolResult<()> {
        if points.len() < 2 {
            return Err(ProtocolError::InvalidArgument(
                "hid_stroke requires at least 2 waypoints".into(),
            ));
        }
        self.ensure_hid_gate().await;
        self.auto_lift_stale_contacts().await;
        let PreparedStroke {
            trajectory,
            duration_secs: clamped_duration,
            micro_latch,
        } = prepare_stroke_trajectory(
            points,
            if duration_secs.is_finite() {
                duration_secs
            } else {
                0.4
            },
            samples,
        );
        let &(end_x, end_y) = trajectory.last().unwrap();
        let total_frames = trajectory.len() + 1 + if micro_latch { 4 } else { 0 };
        let extra = Duration::from_secs_f64(clamped_duration)
            .max(Duration::from_millis(
                (total_frames as u64).saturating_mul(35),
            ))
            .min(Duration::from_secs(120));
        let timeout = self.io_timeout + extra;
        self.active_touch_contacts = Some(ActiveTouchContacts::Single(end_x, end_y));

        let mut sent_any = false;
        let first_attempt = with_io_timeout(timeout, "hid_stroke", async {
            let hid = self.ensure_hid_client().await?;
            Self::send_stroke_frames(
                hid,
                &trajectory,
                clamped_duration,
                micro_latch,
                &mut sent_any,
            )
            .await
        })
        .await;

        if let Err(err) = first_attempt {
            self.auto_lift_stale_contacts().await;
            self.reset_hid_client();
            if sent_any || matches!(err, ProtocolError::Timeout(_)) {
                return Err(err);
            }
            debug!(
                "persistent UniversalHID stroke failed before first contact ({err}); reconnecting once"
            );
            self.active_touch_contacts = Some(ActiveTouchContacts::Single(end_x, end_y));
            let mut retry_sent = false;
            let retry = with_io_timeout(timeout, "hid_stroke(retry)", async {
                let hid = self.ensure_hid_client().await?;
                Self::send_stroke_frames(
                    hid,
                    &trajectory,
                    clamped_duration,
                    micro_latch,
                    &mut retry_sent,
                )
                .await
            })
            .await;
            if let Err(retry_err) = retry {
                self.auto_lift_stale_contacts().await;
                self.reset_hid_client();
                return Err(retry_err);
            }
        }
        self.active_touch_contacts = None;
        tokio::time::sleep(Duration::from_millis(25)).await;
        self.invalidate_ax_cache().await;
        Ok(())
    }

    /// Execute a batched HID drawing timeline (interleaved continuous strokes, inline fast taps,
    /// and inline sleeps) over the persistent UniversalHID touchscreen channel with a single HID
    /// gate preflight and a single post-batch AX cache invalidation — eliminating per-swap
    /// IPC/gate/AX overhead for multi-tool / multi-color illustrations, handwriting, and SVG paths.
    pub async fn hid_strokes(
        &mut self,
        strokes: &[StrokeSegment],
        gap_ms: u64,
    ) -> ProtocolResult<usize> {
        if strokes.is_empty() || strokes.len() > 1024 {
            return Err(ProtocolError::InvalidArgument(
                "hid_strokes requires between 1 and 1024 entries".into(),
            ));
        }
        let steps: Vec<PreparedTimelineStep> = strokes.iter().map(prepare_timeline_step).collect();
        let default_gap = Duration::from_millis(gap_ms.clamp(10, 2000));
        self.ensure_hid_gate().await;
        self.auto_lift_stale_contacts().await;

        let last_pt = steps.iter().rev().find_map(|s| match s {
            PreparedTimelineStep::Tap { x, y, .. } => Some((*x, *y)),
            PreparedTimelineStep::Stroke { trajectory, .. } => trajectory.last().copied(),
            PreparedTimelineStep::Sleep { .. } => None,
        });
        let extra = stroke_batch_timeout_extra(strokes, gap_ms);
        let timeout = self.io_timeout + extra;
        if let Some((lx, ly)) = last_pt {
            self.active_touch_contacts = Some(ActiveTouchContacts::Single(lx, ly));
        }

        async fn run_timeline(
            hid: &mut UniversalHidServiceClient<Box<dyn idevice::ReadWrite + 'static>>,
            steps: &[PreparedTimelineStep],
            default_gap: Duration,
            sent_any: &mut bool,
        ) -> ProtocolResult<()> {
            for (idx, step) in steps.iter().enumerate() {
                let is_last = idx + 1 == steps.len();
                match step {
                    PreparedTimelineStep::Sleep { wait } => {
                        if !wait.is_zero() {
                            tokio::time::sleep(*wait).await;
                        }
                    }
                    PreparedTimelineStep::Tap { x, y, hold, after } => {
                        ProtocolSession::send_tap_pulse(hid, *x, *y, *hold).await?;
                        *sent_any = true;
                        let wait =
                            after.unwrap_or(if is_last { Duration::ZERO } else { default_gap });
                        if !wait.is_zero() {
                            tokio::time::sleep(wait).await;
                        }
                    }
                    PreparedTimelineStep::Stroke {
                        trajectory,
                        duration_secs,
                        micro_latch,
                        after,
                    } => {
                        ProtocolSession::send_stroke_frames(
                            hid,
                            trajectory,
                            *duration_secs,
                            *micro_latch,
                            sent_any,
                        )
                        .await?;
                        let wait =
                            after.unwrap_or(if is_last { Duration::ZERO } else { default_gap });
                        if !wait.is_zero() {
                            tokio::time::sleep(wait).await;
                        }
                    }
                }
            }
            Ok(())
        }

        let mut sent_any = false;
        let first_attempt = with_io_timeout(timeout, "hid_strokes", async {
            let hid = self.ensure_hid_client().await?;
            run_timeline(hid, &steps, default_gap, &mut sent_any).await
        })
        .await;

        if let Err(err) = first_attempt {
            self.auto_lift_stale_contacts().await;
            self.reset_hid_client();
            if sent_any || matches!(err, ProtocolError::Timeout(_)) {
                return Err(err);
            }
            debug!(
                "persistent UniversalHID batch timeline failed before first contact ({err}); reconnecting once"
            );
            if let Some((lx, ly)) = last_pt {
                self.active_touch_contacts = Some(ActiveTouchContacts::Single(lx, ly));
            }
            let mut retry_sent = false;
            let retry = with_io_timeout(timeout, "hid_strokes(retry)", async {
                let hid = self.ensure_hid_client().await?;
                run_timeline(hid, &steps, default_gap, &mut retry_sent).await
            })
            .await;
            if let Err(retry_err) = retry {
                self.auto_lift_stale_contacts().await;
                self.reset_hid_client();
                return Err(retry_err);
            }
        }
        self.active_touch_contacts = None;
        tokio::time::sleep(Duration::from_millis(25)).await;
        self.invalidate_ax_cache().await;
        Ok(steps.len())
    }

    async fn send_pinch_frames(
        hid: &mut UniversalHidServiceClient<Box<dyn idevice::ReadWrite + 'static>>,
        frames: &[[TouchscreenContact; 2]],
        duration_secs: f64,
    ) -> ProtocolResult<()> {
        let Some((first_frame, rest)) = frames.split_first() else {
            return Ok(());
        };
        let motion_frames = rest.len().saturating_sub(PINCH_LIFT_SETTLE_FRAMES).max(1);
        let delay_ms = ((duration_secs.max(0.1) * 1000.0) / motion_frames as f64).round() as u64;

        // Land initial two-finger contact (IDs 0 and 1) and hold briefly so iOS UIPinchGestureRecognizer latches.
        hid.send_multitouch(first_frame, None).await?;
        tokio::time::sleep(PINCH_INITIAL_HOLD).await;

        let settle_start = rest.len().saturating_sub(PINCH_LIFT_SETTLE_FRAMES);
        for (idx, frame) in rest.iter().enumerate() {
            hid.send_multitouch(frame, None).await?;
            let wait = if idx >= settle_start {
                PINCH_LIFT_SETTLE_INTERVAL
            } else {
                Duration::from_millis(delay_ms.max(8))
            };
            tokio::time::sleep(wait).await;
        }

        if let Some(last) = frames.last() {
            let mut release = *last;
            for c in &mut release {
                c.touching = false;
            }
            hid.send_multitouch(&release, None).await?;
        }
        Ok(())
    }

    async fn send_indigo_pinch_frames(
        indigo: &mut IndigoHidClient<Box<dyn idevice::ReadWrite + 'static>>,
        frames: &[[TouchscreenContact; 2]],
        duration_secs: f64,
    ) -> ProtocolResult<()> {
        let Some((first_frame, rest)) = frames.split_first() else {
            return Ok(());
        };
        let motion_frames = rest.len().saturating_sub(PINCH_LIFT_SETTLE_FRAMES).max(1);
        let delay_ms = ((duration_secs.max(0.1) * 1000.0) / motion_frames as f64).round() as u64;

        let p1 = hid_u16_to_indigo_normalized(first_frame[0].x, first_frame[0].y);
        let p2 = hid_u16_to_indigo_normalized(first_frame[1].x, first_frame[1].y);
        indigo
            .send_digitizer(
                p1,
                Some(p2),
                DigitizerEventType::Start,
                DigitizerEdge::None,
                DigitizerTarget::MainScreen,
            )
            .await?;
        tokio::time::sleep(PINCH_INITIAL_HOLD).await;

        let settle_start = rest.len().saturating_sub(PINCH_LIFT_SETTLE_FRAMES);
        for (idx, frame) in rest.iter().enumerate() {
            let fp1 = hid_u16_to_indigo_normalized(frame[0].x, frame[0].y);
            let fp2 = hid_u16_to_indigo_normalized(frame[1].x, frame[1].y);
            indigo
                .send_digitizer(
                    fp1,
                    Some(fp2),
                    DigitizerEventType::Position,
                    DigitizerEdge::None,
                    DigitizerTarget::MainScreen,
                )
                .await?;
            let wait = if idx >= settle_start {
                PINCH_LIFT_SETTLE_INTERVAL
            } else {
                Duration::from_millis(delay_ms.max(8))
            };
            tokio::time::sleep(wait).await;
        }

        if let Some(last) = frames.last() {
            let lp1 = hid_u16_to_indigo_normalized(last[0].x, last[0].y);
            let lp2 = hid_u16_to_indigo_normalized(last[1].x, last[1].y);
            indigo
                .send_digitizer(
                    lp1,
                    Some(lp2),
                    DigitizerEventType::End,
                    DigitizerEdge::None,
                    DigitizerTarget::MainScreen,
                )
                .await?;
        }
        Ok(())
    }

    async fn hid_pinch_indigo(
        &mut self,
        frames: &[[TouchscreenContact; 2]],
        clamped_duration: f64,
        timeout: Duration,
    ) -> ProtocolResult<()> {
        let last_pair = frames.last().map(|f| {
            (
                hid_u16_to_indigo_normalized(f[0].x, f[0].y),
                hid_u16_to_indigo_normalized(f[1].x, f[1].y),
            )
        });
        self.active_touch_contacts =
            last_pair.map(|(p1, p2)| ActiveTouchContacts::IndigoDual(p1, p2));
        let first_attempt = with_io_timeout(timeout, "hid_pinch(indigo)", async {
            let indigo = self.ensure_indigo_hid_client(timeout).await?;
            Self::send_indigo_pinch_frames(indigo, frames, clamped_duration).await
        })
        .await;
        if let Err(err) = first_attempt {
            self.auto_lift_stale_contacts().await;
            self.reset_indigo_hid_client();
            if matches!(err, ProtocolError::Timeout(_)) {
                return Err(err);
            }
            debug!("persistent IndigoHID pinch failed ({err}); reconnecting once");
            self.active_touch_contacts =
                last_pair.map(|(p1, p2)| ActiveTouchContacts::IndigoDual(p1, p2));
            let retry = with_io_timeout(timeout, "hid_pinch(indigo_retry)", async {
                let indigo = self.ensure_indigo_hid_client(timeout).await?;
                Self::send_indigo_pinch_frames(indigo, frames, clamped_duration).await
            })
            .await;
            if let Err(retry_err) = retry {
                self.auto_lift_stale_contacts().await;
                self.reset_indigo_hid_client();
                return Err(retry_err);
            }
        }
        self.active_touch_contacts = None;
        tokio::time::sleep(INDIGO_POST_RELEASE_SETTLE).await;
        self.invalidate_ax_cache().await;
        Ok(())
    }

    /// Two-finger pinch/zoom centered at `(cx, cy)` in 16-bit HID coordinates.
    ///
    /// Uses `IndigoHidClient::send_digitizer` (`pointOne` + `pointTwo`) by default when advertised
    /// in RSD, falling back to `UniversalHidServiceClient::send_multitouch` with iOS-canonical
    /// contact IDs `[0, 1]`, smoothstep easing, a 40 ms initial hold, and 4×30 ms lift-settle
    /// frames before releasing contact.
    pub async fn hid_pinch(
        &mut self,
        cx: u16,
        cy: u16,
        scale: f64,
        rotate_deg: f64,
        duration_secs: f64,
        steps: usize,
    ) -> ProtocolResult<()> {
        self.ensure_hid_gate().await;
        self.auto_lift_stale_contacts().await;
        let clamped_duration = if duration_secs.is_finite() {
            duration_secs.clamp(0.0, 30.0)
        } else {
            0.35
        };
        let frames = plan_pinch_contacts(cx, cy, scale, rotate_deg, steps);
        let last_contacts = frames.last().map(|f| f.to_vec()).unwrap_or_default();
        let extra = Duration::from_secs_f64(clamped_duration)
            + PINCH_INITIAL_HOLD
            + PINCH_LIFT_SETTLE_INTERVAL * (PINCH_LIFT_SETTLE_FRAMES as u32);
        let timeout = self.io_timeout + extra;
        let (requested, effective) = self.resolved_touch_transport();
        if effective == TouchTransport::Indigo {
            match self
                .hid_pinch_indigo(&frames, clamped_duration, timeout)
                .await
            {
                Ok(()) => return Ok(()),
                Err(err)
                    if requested == TouchTransport::Auto
                        && !matches!(err, ProtocolError::Timeout(_)) =>
                {
                    warn!(
                        "IndigoHID digitizer pinch failed ({err}); falling back to UniversalHID multitouch"
                    );
                }
                Err(err) => return Err(err),
            }
        }
        self.active_touch_contacts = Some(ActiveTouchContacts::Multi(last_contacts.clone()));
        let first_attempt = with_io_timeout(timeout, "hid_pinch", async {
            let hid = self.ensure_hid_client().await?;
            Self::send_pinch_frames(hid, &frames, clamped_duration).await
        })
        .await;
        if let Err(err) = first_attempt {
            self.auto_lift_stale_contacts().await;
            self.reset_hid_client();
            if matches!(err, ProtocolError::Timeout(_)) {
                return Err(err);
            }
            debug!("persistent UniversalHID pinch failed ({err}); reconnecting once");
            self.active_touch_contacts = Some(ActiveTouchContacts::Multi(last_contacts));
            let retry = with_io_timeout(timeout, "hid_pinch(retry)", async {
                let hid = self.ensure_hid_client().await?;
                Self::send_pinch_frames(hid, &frames, clamped_duration).await
            })
            .await;
            if let Err(retry_err) = retry {
                self.auto_lift_stale_contacts().await;
                self.reset_hid_client();
                return Err(retry_err);
            }
        }
        self.active_touch_contacts = None;
        tokio::time::sleep(TOUCH_POST_RELEASE_SETTLE).await;
        self.invalidate_ax_cache().await;
        Ok(())
    }

    /// Send a single key chord on an active `UniversalHidServiceClient` virtual keyboard.
    async fn send_main_keyboard_chord(
        hid: &mut UniversalHidServiceClient<Box<dyn idevice::ReadWrite + 'static>>,
        kb: &mut idevice::services::core_device::MainKeyboardService,
        modifiers: &[u16],
        usage: u16,
    ) -> ProtocolResult<()> {
        let mut mod_usages = Vec::with_capacity(modifiers.len());
        for &m in modifiers {
            mod_usages.push(KeyboardUsage::new(m).map_err(|e| {
                ProtocolError::InvalidArgument(format!("invalid HID modifier usage 0x{m:02x}: {e}"))
            })?);
        }
        let key_usage = KeyboardUsage::new(usage).map_err(|e| {
            ProtocolError::InvalidArgument(format!("invalid HID key usage 0x{usage:02x}: {e}"))
        })?;
        if !mod_usages.is_empty() {
            hid.set_main_keyboard_usages(kb, mod_usages.iter().copied())
                .await
                .map_err(|e| ProtocolError::Connection(format!("mainKeyboard modifiers: {e}")))?;
            tokio::time::sleep(Duration::from_millis(35)).await;
        }
        let mut combo = mod_usages;
        combo.push(key_usage);
        hid.set_main_keyboard_usages(kb, combo)
            .await
            .map_err(|e| ProtocolError::Connection(format!("mainKeyboard chord: {e}")))?;
        tokio::time::sleep(Duration::from_millis(35)).await;
        hid.set_main_keyboard_usages(kb, [])
            .await
            .map_err(|e| ProtocolError::Connection(format!("mainKeyboard release: {e}")))?;
        tokio::time::sleep(Duration::from_millis(20)).await;
        Ok(())
    }

    /// Press a named key or modifier combo (e.g. `enter`, `cmd+a`, `cmd+v`) via UniversalHID
    /// ephemeral `mainKeyboard` on the persistent `hid_client` (always removed after use so iOS
    /// software keyboard is never suppressed).
    pub async fn hid_press_key(&mut self, key_spec: &str, count: usize) -> ProtocolResult<()> {
        self.ensure_hid_gate().await;
        let chord = parse_key_combo(key_spec)?;
        let timeout = self.io_timeout + Duration::from_millis((count.max(1) as u64).min(200) * 100);
        let attach_settle = self.warmup_policy.keyboard_attach_settle;
        let first = with_io_timeout(timeout, "hid_press_key", async {
            let hid = self.ensure_hid_client().await?;
            let mut kb = hid.create_main_keyboard().await.map_err(|e| {
                ProtocolError::Connection(format!("create_main_keyboard failed: {e}"))
            })?;
            tokio::time::sleep(attach_settle).await;
            let mut res = Ok(());
            for _ in 0..count.max(1) {
                if let Err(err) =
                    Self::send_main_keyboard_chord(hid, &mut kb, &chord.modifiers, chord.usage)
                        .await
                {
                    res = Err(err);
                    break;
                }
            }
            if let Ok(Err(err)) =
                tokio::time::timeout(Duration::from_secs(3), hid.remove_main_keyboard(&mut kb))
                    .await
            {
                debug!("remove_main_keyboard cleanup warning: {err}");
            }
            res
        })
        .await;
        let res = match first {
            Ok(()) => Ok(()),
            Err(err) => {
                self.reset_hid_client();
                if matches!(err, ProtocolError::Timeout(_)) {
                    Err(err)
                } else {
                    debug!("persistent UniversalHID key press failed ({err}); reconnecting once");
                    let retry = with_io_timeout(timeout, "hid_press_key(retry)", async {
                        let hid = self.ensure_hid_client().await?;
                        let mut kb = hid.create_main_keyboard().await.map_err(|e| {
                            ProtocolError::Connection(format!("create_main_keyboard failed: {e}"))
                        })?;
                        tokio::time::sleep(attach_settle).await;
                        let mut res = Ok(());
                        for _ in 0..count.max(1) {
                            if let Err(err) = Self::send_main_keyboard_chord(
                                hid,
                                &mut kb,
                                &chord.modifiers,
                                chord.usage,
                            )
                            .await
                            {
                                res = Err(err);
                                break;
                            }
                        }
                        if let Ok(Err(err)) = tokio::time::timeout(
                            Duration::from_secs(3),
                            hid.remove_main_keyboard(&mut kb),
                        )
                        .await
                        {
                            debug!("remove_main_keyboard cleanup warning: {err}");
                        }
                        res
                    })
                    .await;
                    if retry.is_err() {
                        self.reset_hid_client();
                    }
                    retry
                }
            }
        };
        self.invalidate_ax_cache().await;
        res
    }

    async fn ensure_pasteboard_pool(
        &mut self,
    ) -> ProtocolResult<PasteboardPool<RsdPasteboardReader, RsdPasteboardWriter>> {
        if let Some(ref pool) = self.pasteboard_pool {
            return Ok(pool.clone());
        }
        let timeout = self.io_timeout;
        let reader_client: PasteboardServiceClient<Box<dyn idevice::ReadWrite + 'static>> = self
            .tunnel
            .connect_service_with_timeout(&mut self.handshake, timeout)
            .await?;

        let svc_name =
            <PasteboardServiceClient<Box<dyn idevice::ReadWrite + 'static>> as RsdService>::rsd_service_name();
        let port = self
            .handshake
            .services
            .get(svc_name.as_ref())
            .ok_or_else(|| ProtocolError::Service {
                service: svc_name.to_string(),
                message: "service not advertised in RSD handshake".to_string(),
            })?
            .port;
        let writer_xpc = with_io_timeout(
            timeout,
            "connect_service(pasteboardservice_writer)",
            async {
                let stream = self.tunnel.connect_port_inner(port).await?;
                let mut xpc = RemoteXpcClient::new(stream)
                    .await
                    .map_err(ProtocolError::Idevice)?;
                xpc.do_handshake().await.map_err(ProtocolError::Idevice)?;
                Ok(xpc)
            },
        )
        .await?;

        let pool = PasteboardPool::new(
            RsdPasteboardReader {
                client: Mutex::new(reader_client),
                io_timeout: timeout,
            },
            RsdPasteboardWriter {
                xpc: Mutex::new(writer_xpc),
                io_timeout: timeout,
            },
            PasteboardPoolConfig::default(),
        );
        self.pasteboard_pool = Some(pool.clone());
        Ok(pool)
    }

    /// Most recent clipboard restore/clear warning recorded by [`Self::hid_type_text`], if any.
    pub fn last_clipboard_restore_warning(&self) -> Option<&str> {
        self.last_clipboard_restore_warning.as_deref()
    }

    /// Take and clear the most recent clipboard restore/clear warning recorded by [`Self::hid_type_text`].
    pub fn take_clipboard_restore_warning(&mut self) -> Option<String> {
        self.last_clipboard_restore_warning.take()
    }

    /// Read the device's general pasteboard (text + UTI metadata + image presence) without mutating it.
    pub async fn get_clipboard(
        &mut self,
    ) -> ProtocolResult<crate::pasteboard_pool::ClipboardContent> {
        let timeout = self.io_timeout.min(Duration::from_secs(10));
        let deadline = tokio::time::Instant::now() + timeout;
        let reused_cached_pool = self.pasteboard_pool.is_some();
        let pool = match tokio::time::timeout_at(deadline, self.ensure_pasteboard_pool()).await {
            Ok(Ok(pool)) => pool,
            Ok(Err(err)) => {
                self.pasteboard_pool = None;
                return Err(err);
            }
            Err(_) => {
                self.pasteboard_pool = None;
                return Err(ProtocolError::Timeout(format!(
                    "get_clipboard(connect) timed out after {:.1}s",
                    timeout.as_secs_f64()
                )));
            }
        };
        match tokio::time::timeout_at(
            deadline,
            pool.pull_snapshot(
                idevice::services::core_device::DataInclusionPolicy::PromiseSecondary,
            ),
        )
        .await
        {
            Ok(Ok(snap)) => Ok(crate::pasteboard_pool::ClipboardContent::from_snapshot(
                &snap,
            )),
            Ok(Err(err)) if should_retry_stale_pasteboard_pool(reused_cached_pool, &err) => {
                debug!(
                    "PasteboardPool get_clipboard failed on cached pool ({err}); reconnecting pool once"
                );
                self.pasteboard_pool = None;
                let fresh_pool =
                    match tokio::time::timeout_at(deadline, self.ensure_pasteboard_pool()).await {
                        Ok(Ok(pool)) => pool,
                        Ok(Err(reconn_err)) => {
                            self.pasteboard_pool = None;
                            return Err(reconn_err);
                        }
                        Err(_) => {
                            self.pasteboard_pool = None;
                            return Err(ProtocolError::Timeout(format!(
                                "get_clipboard(reconnect) timed out after {:.1}s",
                                timeout.as_secs_f64()
                            )));
                        }
                    };
                match tokio::time::timeout_at(
                    deadline,
                    fresh_pool.pull_snapshot(
                        idevice::services::core_device::DataInclusionPolicy::PromiseSecondary,
                    ),
                )
                .await
                {
                    Ok(Ok(snap)) => Ok(crate::pasteboard_pool::ClipboardContent::from_snapshot(
                        &snap,
                    )),
                    Ok(Err(retry_err)) => {
                        self.pasteboard_pool = None;
                        Err(retry_err)
                    }
                    Err(_) => {
                        self.pasteboard_pool = None;
                        Err(ProtocolError::Timeout(format!(
                            "get_clipboard(pull) timed out after {:.1}s",
                            timeout.as_secs_f64()
                        )))
                    }
                }
            }
            Ok(Err(err)) => {
                self.pasteboard_pool = None;
                Err(err)
            }
            Err(_) => {
                self.pasteboard_pool = None;
                Err(ProtocolError::Timeout(format!(
                    "get_clipboard(pull) timed out after {:.1}s",
                    timeout.as_secs_f64()
                )))
            }
        }
    }

    /// Write plain UTF-8 text to the device's general pasteboard with `localOnly: true`
    /// Universal Clipboard isolation and read-back verification.
    pub async fn set_clipboard_text(
        &mut self,
        text: &str,
    ) -> ProtocolResult<crate::pasteboard_pool::PasteboardWriteReceipt> {
        let timeout = self.io_timeout.min(Duration::from_secs(10));
        let deadline = tokio::time::Instant::now() + timeout;
        let reused_cached_pool = self.pasteboard_pool.is_some();
        let pool = match tokio::time::timeout_at(deadline, self.ensure_pasteboard_pool()).await {
            Ok(Ok(pool)) => pool,
            Ok(Err(err)) => {
                self.pasteboard_pool = None;
                return Err(err);
            }
            Err(_) => {
                self.pasteboard_pool = None;
                return Err(ProtocolError::Timeout(format!(
                    "set_clipboard_text(connect) timed out after {:.1}s",
                    timeout.as_secs_f64()
                )));
            }
        };
        match tokio::time::timeout_at(deadline, pool.set_and_verify(text)).await {
            Ok(Ok(receipt)) => Ok(receipt),
            Ok(Err(err)) if should_retry_stale_pasteboard_pool(reused_cached_pool, &err) => {
                debug!(
                    "PasteboardPool set_clipboard_text failed on cached pool ({err}); reconnecting pool once"
                );
                self.pasteboard_pool = None;
                let fresh_pool =
                    match tokio::time::timeout_at(deadline, self.ensure_pasteboard_pool()).await {
                        Ok(Ok(pool)) => pool,
                        Ok(Err(reconn_err)) => {
                            self.pasteboard_pool = None;
                            return Err(reconn_err);
                        }
                        Err(_) => {
                            self.pasteboard_pool = None;
                            return Err(ProtocolError::Timeout(format!(
                                "set_clipboard_text(reconnect) timed out after {:.1}s",
                                timeout.as_secs_f64()
                            )));
                        }
                    };
                match tokio::time::timeout_at(deadline, fresh_pool.set_and_verify(text)).await {
                    Ok(Ok(receipt)) => Ok(receipt),
                    Ok(Err(retry_err)) => {
                        self.pasteboard_pool = None;
                        Err(retry_err)
                    }
                    Err(_) => {
                        self.pasteboard_pool = None;
                        Err(ProtocolError::Timeout(format!(
                            "set_clipboard_text(write) timed out after {:.1}s",
                            timeout.as_secs_f64()
                        )))
                    }
                }
            }
            Ok(Err(err)) => {
                self.pasteboard_pool = None;
                Err(err)
            }
            Err(_) => {
                self.pasteboard_pool = None;
                Err(ProtocolError::Timeout(format!(
                    "set_clipboard_text(write) timed out after {:.1}s",
                    timeout.as_secs_f64()
                )))
            }
        }
    }

    /// Write a binary image (`public.png` or `public.jpeg`) to the device's general pasteboard
    /// with `localOnly: true` Universal Clipboard isolation and read-back verification.
    pub async fn set_clipboard_image(
        &mut self,
        bytes: &[u8],
        uti: &str,
    ) -> ProtocolResult<crate::pasteboard_pool::PasteboardRestoreReceipt> {
        if bytes.is_empty() {
            return Err(ProtocolError::InvalidArgument(
                "clipboard image payload must not be empty".into(),
            ));
        }
        if bytes.len() > crate::pasteboard_pool::MAX_PASTEBOARD_BACKUP_BYTES {
            return Err(ProtocolError::InvalidArgument(format!(
                "clipboard image payload ({} bytes) exceeds {} byte limit",
                bytes.len(),
                crate::pasteboard_pool::MAX_PASTEBOARD_BACKUP_BYTES
            )));
        }
        let timeout = self.io_timeout.min(Duration::from_secs(15));
        let deadline = tokio::time::Instant::now() + timeout;
        let reused_cached_pool = self.pasteboard_pool.is_some();
        let pool = match tokio::time::timeout_at(deadline, self.ensure_pasteboard_pool()).await {
            Ok(Ok(pool)) => pool,
            Ok(Err(err)) => {
                self.pasteboard_pool = None;
                return Err(err);
            }
            Err(_) => {
                self.pasteboard_pool = None;
                return Err(ProtocolError::Timeout(format!(
                    "set_clipboard_image(connect) timed out after {:.1}s",
                    timeout.as_secs_f64()
                )));
            }
        };
        let items = [crate::pasteboard_pool::PasteboardWriteItem::from_image(
            bytes, uti,
        )];
        match tokio::time::timeout_at(deadline, pool.set_items_and_verify(&items)).await {
            Ok(Ok(receipt)) => Ok(receipt),
            Ok(Err(err)) if should_retry_stale_pasteboard_pool(reused_cached_pool, &err) => {
                debug!(
                    "PasteboardPool set_clipboard_image failed on cached pool ({err}); reconnecting pool once"
                );
                self.pasteboard_pool = None;
                let fresh_pool =
                    match tokio::time::timeout_at(deadline, self.ensure_pasteboard_pool()).await {
                        Ok(Ok(pool)) => pool,
                        Ok(Err(reconn_err)) => {
                            self.pasteboard_pool = None;
                            return Err(reconn_err);
                        }
                        Err(_) => {
                            self.pasteboard_pool = None;
                            return Err(ProtocolError::Timeout(format!(
                                "set_clipboard_image(reconnect) timed out after {:.1}s",
                                timeout.as_secs_f64()
                            )));
                        }
                    };
                match tokio::time::timeout_at(deadline, fresh_pool.set_items_and_verify(&items))
                    .await
                {
                    Ok(Ok(receipt)) => Ok(receipt),
                    Ok(Err(retry_err)) => {
                        self.pasteboard_pool = None;
                        Err(retry_err)
                    }
                    Err(_) => {
                        self.pasteboard_pool = None;
                        Err(ProtocolError::Timeout(format!(
                            "set_clipboard_image(write) timed out after {:.1}s",
                            timeout.as_secs_f64()
                        )))
                    }
                }
            }
            Ok(Err(err)) => {
                self.pasteboard_pool = None;
                Err(err)
            }
            Err(_) => {
                self.pasteboard_pool = None;
                Err(ProtocolError::Timeout(format!(
                    "set_clipboard_image(write) timed out after {:.1}s",
                    timeout.as_secs_f64()
                )))
            }
        }
    }

    /// Type text using dual-connection [`PasteboardPool`] + `Cmd+V` (IME-safe for Korean & English,
    /// isolating `PULL_REPLY` from `SET_REPLY`, stamping `localOnly: true` metadata, and preserving
    /// binary images / rich-text clipboard items across paste) or direct ASCII HID over an
    /// ephemeral UniversalHID `mainKeyboard` service.
    ///
    /// Any non-fatal clipboard restore/clear warning is logged and recorded in
    /// [`Self::last_clipboard_restore_warning`] (and returned directly by
    /// [`Self::hid_type_text_detailed`]).
    pub async fn hid_type_text(
        &mut self,
        text: &str,
        type_method: &str,
        clear: bool,
        submit: bool,
    ) -> ProtocolResult<&'static str> {
        let outcome = self
            .hid_type_text_detailed(text, type_method, clear, submit)
            .await?;
        Ok(if outcome.method_used == "pasteboard" {
            "pasteboard"
        } else {
            "hid"
        })
    }

    /// Detailed variant of [`Self::hid_type_text`] returning both the typing method used and any
    /// `clipboard_restore_warning` surfaced if restoring or clearing the user's clipboard failed,
    /// mismatched verification, or timed out.
    pub async fn hid_type_text_detailed(
        &mut self,
        text: &str,
        type_method: &str,
        clear: bool,
        submit: bool,
    ) -> ProtocolResult<HidTypeTextOutcome> {
        self.last_clipboard_restore_warning = None;
        self.ensure_hid_gate().await;
        // Prefer Pasteboard + Cmd+V in `auto` mode too: raw HID scancodes get garbled
        // when the iPhone's active IME is non-US (e.g. Korean 2-beolsik).
        let want_paste = match type_method.trim().to_ascii_lowercase().as_str() {
            "hid" => false,
            "pasteboard" | "auto" | "" => true,
            _ => true,
        };

        let timeout = self.io_timeout;
        let op_extra = Duration::from_millis((text.chars().count() as u64).min(300) * 100);
        let op_deadline = tokio::time::Instant::now() + timeout + op_extra;
        let mut paste_ready = false;
        let mut attempted_pasteboard_write = false;
        let mut prior_backup: Option<PasteboardBackup> = None;
        let mut backup_succeeded = false;
        let mut backup_lossy = false;
        let mut early_paste_err: Option<ProtocolError> = None;
        if want_paste {
            let reused_cached_pool = self.pasteboard_pool.is_some();
            let mut pool = match tokio::time::timeout_at(op_deadline, self.ensure_pasteboard_pool())
                .await
            {
                Ok(Ok(p)) => p,
                Ok(Err(e)) => return Err(e),
                Err(_) => {
                    self.pasteboard_pool = None;
                    return Err(ProtocolError::Timeout(
                        "pasteboard pool connect exceeded hid_type_text operation deadline".into(),
                    ));
                }
            };
            // Lossless multi-item snapshot of prior clipboard (images, HTML, RTF, plain text)
            // on the dedicated Read channel so photos/rich-text survive temporary typing.
            // If we reused a cached pool and hit a non-timeout stream/I/O error before mutating
            // any device state, reconnect once and retry cleanly.
            let backup_res = match tokio::time::timeout_at(op_deadline, pool.read_full_backup())
                .await
            {
                Ok(Ok(backup)) => Ok(backup),
                Ok(Err(err)) if should_retry_stale_pasteboard_pool(reused_cached_pool, &err) => {
                    debug!(
                        "PasteboardPool read_full_backup failed on cached pool ({err}); reconnecting pool once"
                    );
                    self.pasteboard_pool = None;
                    let now = tokio::time::Instant::now();
                    let reconnect_deadline = now
                        + pasteboard_backup_reconnect_budget(
                            op_deadline.saturating_duration_since(now),
                        );
                    match tokio::time::timeout_at(reconnect_deadline, self.ensure_pasteboard_pool())
                        .await
                    {
                        Ok(Ok(fresh_pool)) => {
                            pool = fresh_pool;
                            match tokio::time::timeout_at(
                                reconnect_deadline,
                                pool.read_full_backup(),
                            )
                            .await
                            {
                                Ok(res) => res,
                                Err(_) => Err(ProtocolError::Timeout(
                                    "pasteboard read_full_backup retry timed out within reconnect budget"
                                        .into(),
                                )),
                            }
                        }
                        Ok(Err(reconn_err)) => Err(reconn_err),
                        Err(_) => Err(ProtocolError::Timeout(
                            "pasteboard reconnect during read_full_backup timed out within reconnect budget"
                                .into(),
                        )),
                    }
                }
                Ok(Err(err)) => Err(err),
                Err(_) => Err(ProtocolError::Timeout(
                    "pasteboard read_full_backup timed out before operation deadline".into(),
                )),
            };
            match backup_res {
                Ok(backup) => {
                    backup_succeeded = true;
                    backup_lossy =
                        backup.had_non_restorable_promised_items || backup.truncated_by_size_limit;
                    prior_backup = Some(backup);
                }
                Err(err) => {
                    // An internal timeout or stream error inside `read_full_backup()` can leave
                    // the cached reader out of sync; drop the pool so the next backup reconnects cleanly.
                    self.pasteboard_pool = None;
                    warn!(
                        "PasteboardPool read_full_backup failed ({err}); pool reset to avoid stale reads and destructive clipboard overwrite"
                    );
                }
            }
            // Deep 3: If backup failed OR the clipboard holds promised/oversized items that cannot
            // be losslessly restored, NEVER overwrite the user's clipboard. Prefer ASCII HID typing
            // when possible, or fail closed with `PASTEBOARD_BACKUP_UNSAFE` before writing.
            if !backup_succeeded || backup_lossy {
                let can_preserve_via_hid = !type_method.eq_ignore_ascii_case("pasteboard")
                    && !requires_pasteboard_typing(text);
                if can_preserve_via_hid {
                    warn!(
                        backup_succeeded,
                        backup_lossy,
                        "clipboard cannot be losslessly snapshotted; using ASCII HID typing to preserve user clipboard"
                    );
                } else {
                    return Err(ProtocolError::InvalidArgument(format!(
                        "PASTEBOARD_BACKUP_UNSAFE: refusing to overwrite user clipboard without a lossless backup (backup_succeeded={backup_succeeded}, backup_lossy={backup_lossy}). Clear/copy plain text on the iPhone or use ASCII HID typing."
                    )));
                }
            } else {
                attempted_pasteboard_write = true;
                // Bound the entire pasteboard write + reconnect retry to `op_deadline` so a hung
                // write/reconnect ALWAYS exits into the bounded clipboard restore block (`Deep 3`)
                // well before `backend.rs`'s outer `PASTEBOARD_RESTORE_HEADROOM` expires.
                let write_attempt = match tokio::time::timeout_at(op_deadline, async {
                    match pool.set_and_verify(text).await {
                        Ok(receipt) => Ok(receipt),
                        Err(first_err) if !matches!(first_err, ProtocolError::Timeout(_)) => {
                            debug!("PasteboardPool set_and_verify failed ({first_err}); reconnecting pool once");
                            self.pasteboard_pool = None;
                            let now = tokio::time::Instant::now();
                            let reconn_deadline = now
                                + pasteboard_backup_reconnect_budget(
                                    op_deadline.saturating_duration_since(now),
                                );
                            match tokio::time::timeout_at(reconn_deadline, async {
                                let fresh_pool = self.ensure_pasteboard_pool().await?;
                                pool = fresh_pool;
                                pool.set_and_verify(text).await
                            })
                            .await
                            {
                                Ok(res) => res,
                                Err(_) => Err(ProtocolError::Timeout(
                                    "pasteboard reconnect during set_and_verify timed out within reconnect budget"
                                        .into(),
                                )),
                            }
                        }
                        Err(err) => Err(err),
                    }
                })
                .await
                {
                    Ok(res) => res,
                    Err(_) => Err(ProtocolError::Timeout(
                        "pasteboard set_and_verify exceeded hid_type_text operation deadline".into(),
                    )),
                };
                // Require verified readback (`receipt.matched == true`) before sending `Cmd+V`.
                // On mismatch or error, fall back to ASCII HID when safe or fail closed.
                match evaluate_temp_pasteboard_write_decision(write_attempt, type_method, text) {
                    Ok(true) => {
                        tokio::time::sleep(Duration::from_millis(30)).await;
                        paste_ready = true;
                    }
                    Ok(false) => {
                        self.pasteboard_pool = None;
                        warn!(
                            "PasteboardPool temporary write could not be verified; restoring prior clipboard and falling back to ASCII HID"
                        );
                    }
                    Err(err) => {
                        self.pasteboard_pool = None;
                        early_paste_err = Some(err);
                    }
                }
            }
        }

        let res = if let Some(err) = early_paste_err {
            Err(err)
        } else {
            let remaining = op_deadline
                .saturating_duration_since(tokio::time::Instant::now())
                .max(Duration::from_millis(500));
            let kb_timeout = remaining.min(timeout + op_extra);
            let attach_settle = self.warmup_policy.keyboard_attach_settle;
            let kb_res = with_io_timeout(kb_timeout, "hid_type_text", async {
                let hid = self.ensure_hid_client().await?;
                let mut kb = hid.create_main_keyboard().await.map_err(|e| {
                    ProtocolError::Connection(format!("create_main_keyboard failed: {e}"))
                })?;
                tokio::time::sleep(attach_settle).await;

                let inner: ProtocolResult<&'static str> = async {
                    if clear {
                        let cmd_a = parse_key_combo("cmd+a")?;
                        Self::send_main_keyboard_chord(hid, &mut kb, &cmd_a.modifiers, cmd_a.usage)
                            .await?;
                        tokio::time::sleep(Duration::from_millis(30)).await;
                        let bs = parse_key_combo("backspace")?;
                        Self::send_main_keyboard_chord(hid, &mut kb, &bs.modifiers, bs.usage)
                            .await?;
                        tokio::time::sleep(Duration::from_millis(30)).await;
                    }

                    let used_method = if paste_ready {
                        Self::send_main_keyboard_chord(hid, &mut kb, &[MOD_LEFT_GUI], 0x19).await?;
                        tokio::time::sleep(RECOMMENDED_PASTE_SETTLE_DELAY).await;
                        "pasteboard"
                    } else {
                        Self::type_ascii_main_keyboard(hid, &mut kb, text).await?;
                        "hid"
                    };

                    if submit {
                        tokio::time::sleep(Duration::from_millis(40)).await;
                        let enter = parse_key_combo("enter")?;
                        Self::send_main_keyboard_chord(hid, &mut kb, &enter.modifiers, enter.usage)
                            .await?;
                    }
                    Ok(used_method)
                }
                .await;

                if let Ok(Err(err)) =
                    tokio::time::timeout(Duration::from_secs(3), hid.remove_main_keyboard(&mut kb))
                        .await
                {
                    debug!("remove_main_keyboard cleanup warning: {err}");
                }
                inner
            })
            .await;
            if kb_res.is_err() {
                self.reset_hid_client();
            }
            kb_res
        };

        // Deep 3: Restore-on-all-exits whenever a pasteboard write was even ATTEMPTED (including
        // partial-write/readback-failure and internal HID timeout paths where `paste_ready` may
        // be false). Bounded to 6s so it always finishes inside `backend.rs`'s 10s headroom.
        // Never hide failed, mismatched, or timed-out clipboard restores silently: surface a
        // visible `clipboard_restore_warning` in logs, session state, and `HidTypeTextOutcome`.
        let mut clipboard_restore_warning: Option<String> = None;
        if attempted_pasteboard_write {
            let restore_budget = Duration::from_secs(6);
            match tokio::time::timeout(restore_budget, async {
                let restore_pool = match self.pasteboard_pool.clone() {
                    Some(p) => Ok(p),
                    None => self.ensure_pasteboard_pool().await,
                };
                match restore_pool {
                    Ok(pool) => match prior_backup.as_ref() {
                        Some(backup)
                            if !backup.items.is_empty()
                                || backup.text.as_deref().is_some_and(|t| !t.is_empty()) =>
                        {
                            if !should_skip_clipboard_restore(paste_ready, backup, text) {
                                match pool.restore_backup_and_verify(backup).await {
                                    Ok(receipt) if !receipt.matched => {
                                        receipt.warning_message()
                                    }
                                    Ok(_) => None,
                                    Err(err) => {
                                        self.pasteboard_pool = None;
                                        Some(format!("prior clipboard lossless restore failed: {err}"))
                                    }
                                }
                            } else {
                                None
                            }
                        }
                        _ => {
                            // Backup succeeded and confirmed clipboard had zero items -> strictly
                            // clear to zero items (`items: []`) and verify `snap.items.is_empty()`,
                            // not merely empty text `""` (even if `text` itself was `""`).
                            if backup_succeeded {
                                match pool.clear_and_verify().await {
                                    Ok(receipt) if !receipt.matched => receipt.warning_message(),
                                    Ok(_) => None,
                                    Err(err) => {
                                        self.pasteboard_pool = None;
                                        Some(format!("clipboard verified zero-item clear after paste failed: {err}"))
                                    }
                                }
                            } else {
                                None
                            }
                        }
                    },
                    Err(err) => {
                        self.pasteboard_pool = None;
                        Some(format!(
                            "prior clipboard restore skipped: failed to reconnect PasteboardPool ({err})"
                        ))
                    }
                }
            })
            .await
            {
                Ok(warning) => {
                    clipboard_restore_warning = warning;
                }
                Err(_) => {
                    self.pasteboard_pool = None;
                    clipboard_restore_warning = Some(format!(
                        "prior clipboard restore/clear timed out after {}s (pool reset)",
                        restore_budget.as_secs()
                    ));
                }
            }
            if let Some(ref warning) = clipboard_restore_warning {
                warn!(clipboard_restore_warning = %warning, "clipboard restore warning");
                self.last_clipboard_restore_warning = Some(warning.clone());
            }
        }

        self.invalidate_ax_cache().await;
        res.map(|method_used| HidTypeTextOutcome {
            method_used: method_used.to_owned(),
            clipboard_restore_warning,
        })
    }

    async fn type_ascii_main_keyboard(
        hid: &mut UniversalHidServiceClient<Box<dyn idevice::ReadWrite + 'static>>,
        kb: &mut idevice::services::core_device::MainKeyboardService,
        text: &str,
    ) -> ProtocolResult<()> {
        for ch in text.chars() {
            let Some((shift, usage)) = ascii_char_to_hid(ch) else {
                return Err(ProtocolError::InvalidArgument(format!(
                    "Character {ch:?} cannot be typed via raw ASCII HID; use type_method='pasteboard'"
                )));
            };
            let mods: &[u16] = if shift { &[MOD_LEFT_SHIFT] } else { &[] };
            Self::send_main_keyboard_chord(hid, kb, mods, usage).await?;
        }
        Ok(())
    }

    /// Press a hardware button (`home`, `lock`, `volume_up`, `volume_down`, `mute`, `siri`,
    /// `action`, `camera_control`, or custom `page:usage`).
    pub async fn hid_press_button(&mut self, button: HardwareButton) -> ProtocolResult<()> {
        self.hid_press_button_ms(button, button.default_press_ms())
            .await
    }

    /// Press an arbitrary raw HID `(usage_page, usage)` button, holding for `hold_ms`.
    pub async fn hid_press_usage(
        &mut self,
        usage_page: u16,
        usage: u16,
        hold_ms: u64,
    ) -> ProtocolResult<()> {
        self.hid_press_button_ms(HardwareButton::Custom { usage_page, usage }, hold_ms)
            .await
    }

    /// Press a hardware button (including multi-descriptor Consumer/Vendor chords such as
    /// `HardwareButton::Action` or arbitrary `HardwareButton::Custom`), holding it for `hold_ms`.
    ///
    /// The side button only registers above ~300 ms (see
    /// [`HardwareButton::default_press_ms`]); everything else is a normal tap.
    pub async fn hid_press_button_ms(
        &mut self,
        button: HardwareButton,
        hold_ms: u64,
    ) -> ProtocolResult<()> {
        let sequence = button.hid_usage_sequence();
        let hold_ms = hold_ms.clamp(10, 5_000);
        let timeout = self.io_timeout;
        let res = with_io_timeout(timeout, "hid_press_button", async {
            let indigo = self.ensure_indigo_hid_client(timeout).await?;
            for &(page, code) in &sequence {
                indigo
                    .send_button(u64::from(page), u64::from(code), ButtonState::Down)
                    .await?;
            }
            tokio::time::sleep(Duration::from_millis(hold_ms)).await;
            for &(page, code) in sequence.iter().rev() {
                indigo
                    .send_button(u64::from(page), u64::from(code), ButtonState::Up)
                    .await?;
            }
            Ok(())
        })
        .await;
        if res.is_err() {
            self.indigo_hid_client = None;
        }
        res?;
        self.invalidate_ax_cache().await;
        if matches!(button, HardwareButton::Home) {
            self.reset_transient_ax_cooldown();
        }
        Ok(())
    }

    /// Send a single non-intrusive IndigoHID screen keep-awake pulse (`page=0x0C, code=0x00`).
    pub async fn keep_awake_pulse(&mut self) -> ProtocolResult<()> {
        let timeout = self.io_timeout.min(Duration::from_secs(10));
        let res = with_io_timeout(timeout, "keep_awake_pulse", async {
            let indigo = self.ensure_indigo_hid_client(timeout).await?;
            indigo
                .send_button(
                    INDIGO_KEEP_AWAKE_USAGE_PAGE,
                    INDIGO_KEEP_AWAKE_USAGE_CODE,
                    ButtonState::Down,
                )
                .await?;
            indigo
                .send_button(
                    INDIGO_KEEP_AWAKE_USAGE_PAGE,
                    INDIGO_KEEP_AWAKE_USAGE_CODE,
                    ButtonState::Up,
                )
                .await?;
            Ok(())
        })
        .await;
        if res.is_err() {
            self.indigo_hid_client = None;
        }
        res
    }

    /// Stop any active DisplayService media stream and ensure virtual keyboard surfaces are
    /// cleanly released so the iOS on-screen software keyboard and Camera restore immediately.
    pub async fn sleep_hid_and_display(&mut self) -> ProtocolResult<()> {
        self.auto_lift_stale_contacts().await;
        self.reset_hid_client();
        self.indigo_hid_client = None;
        self.app_service_client = None;
        self.device_info_client = None;
        self.screen_capture_client = None;
        self.pasteboard_pool = None;
        let stop_timeout = self.io_timeout.min(Duration::from_secs(5));
        let had_gate = if let Some(gate) = self.hid_gate.take() {
            let _ = tokio::time::timeout(stop_timeout, gate.stop()).await;
            true
        } else {
            false
        };
        if let TunnelTransport::Adapter(ref mut adapter) = self.tunnel {
            let _ = reap_orphaned_display_streams(adapter, &self.handshake, stop_timeout).await;
        }
        // Only fall back to broad `stop_media_stream()` when this session had no tracked gate to
        // stop selectively (preserving any concurrent sibling session's streams).
        if !had_gate
            && let Ok(mut disp) = self
                .tunnel
                .connect_service_with_timeout::<DisplayServiceClient<Box<dyn idevice::ReadWrite + 'static>>>(
                    &mut self.handshake,
                    stop_timeout,
                )
                .await
        {
            let _ = tokio::time::timeout(stop_timeout, disp.stop_media_stream()).await;
        }
        Ok(())
    }

    /// Start a live HEVC RTP → ISO-BMFF MP4 screen recording (zero ffmpeg).
    pub async fn start_recording(
        &mut self,
        output_path: std::path::PathBuf,
        display_id: i64,
        rotation: u16,
        max_seconds: Option<f64>,
    ) -> ProtocolResult<RecordingStatus> {
        let stop_timeout = self.io_timeout.min(Duration::from_secs(5));
        if let Some(prev) = self.recording.take() {
            let _ = tokio::time::timeout(stop_timeout, prev.stop()).await;
        }
        if let Some(gate) = self.hid_gate.take() {
            let _ = tokio::time::timeout(stop_timeout, gate.stop()).await;
        }
        let timeout = self.io_timeout;
        let media = match &mut self.tunnel {
            TunnelTransport::Adapter(adapter) => {
                start_screen_media_stream_with_timeout(
                    adapter,
                    &mut self.handshake,
                    display_id,
                    timeout,
                )
                .await?
            }
            TunnelTransport::TunneldIp(_) => {
                return Err(ProtocolError::Unsupported(
                    "Live HEVC MP4 recording requires a userspace USB or Wi-Fi tunnel.".into(),
                ));
            }
        };
        let rec = ActiveRecording::start(media, output_path, rotation, max_seconds);
        let st = rec.status().await;
        self.recording = Some(rec);
        Ok(st)
    }

    /// Stop the active screen recording, finalize the MP4 `moov` box, and return metrics.
    pub async fn stop_recording(&mut self) -> ProtocolResult<RecordingStatus> {
        if let Some(rec) = self.recording.take() {
            match tokio::time::timeout(Duration::from_secs(10), rec.stop()).await {
                Ok(st) => Ok(st),
                Err(_) => Err(ProtocolError::Timeout(
                    "stop_recording timed out after 10.0s".into(),
                )),
            }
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

    /// Inspect current screen recording status.
    pub async fn recording_status(&self) -> RecordingStatus {
        if let Some(ref rec) = self.recording {
            rec.status().await
        } else {
            RecordingStatus {
                recording: false,
                output_path: None,
                frames: 0,
                keyframes: 0,
                rtp_packets: 0,
                bytes_written: 0,
                width: None,
                height: None,
                error: None,
            }
        }
    }

    /// Return current live HEVC [`StreamHealth`] (including zero-decode [`MotionMeter`]) if a
    /// video-enabled `DisplayService` stream (`recording` or video `hid_gate`) is currently active.
    /// Returns `None` when `hid_gate` is audio-only so `observe --wait-stable` falls back cleanly
    /// to visual-diff polling without waiting on non-existent video RTP frames.
    pub async fn live_stream_health(&self) -> Option<StreamHealth> {
        if let Some(ref rec) = self.recording {
            Some(rec.stream_health().await)
        } else {
            self.hid_gate
                .as_ref()
                .filter(|g| g.has_video())
                .map(HidAuthGate::stream_health)
        }
    }

    async fn ensure_live_media_tap(&mut self, require_video: bool) -> ProtocolResult<()> {
        let action = plan_media_tap_transition(
            self.recording.is_some(),
            self.hid_gate.as_ref().map(HidAuthGate::has_video),
            require_video,
        );
        let mode = match action {
            MediaTapAction::Reuse => return Ok(()),
            MediaTapAction::Start(mode) => mode,
            MediaTapAction::UpgradeToVideo => {
                let stop_timeout = self.io_timeout.min(Duration::from_secs(5));
                if let Some(gate) = self.hid_gate.take() {
                    let _ = tokio::time::timeout(stop_timeout, gate.stop()).await;
                }
                DisplayStreamMode::AudioAndVideo
            }
        };
        let gate_timeout = self.io_timeout.min(Duration::from_secs(15));
        let display_id = self.resolved_display_id();
        match &mut self.tunnel {
            TunnelTransport::Adapter(adapter) => {
                let stream = start_screen_media_stream_with_mode(
                    adapter,
                    &mut self.handshake,
                    display_id,
                    gate_timeout,
                    mode,
                )
                .await?;
                self.hid_gate =
                    Some(HidAuthGate::from_stream_with_policy(stream, self.warmup_policy).await);
                Ok(())
            }
            TunnelTransport::TunneldIp(_) => Err(ProtocolError::Unsupported(
                "Live DisplayService HEVC/Audio streaming requires a userspace USB or Wi-Fi tunnel."
                    .into(),
            )),
        }
    }

    /// Subscribe to live depacketized HEVC frames from CoreDevice `DisplayService` (starting the
    /// video stream or upgrading an audio-only HID gate if necessary). Returns
    /// `(cached_latest_keyframe, frame_receiver)`.
    pub async fn subscribe_hevc_stream(
        &mut self,
    ) -> ProtocolResult<(
        Option<LiveHevcFrame>,
        tokio::sync::broadcast::Receiver<LiveHevcFrame>,
    )> {
        self.ensure_live_media_tap(true).await?;
        if let Some(ref rec) = self.recording {
            Ok(rec.subscribe_video())
        } else if let Some(ref gate) = self.hid_gate {
            Ok(gate.subscribe_video())
        } else {
            Err(ProtocolError::Connection(
                "DisplayService media tap unavailable".into(),
            ))
        }
    }

    /// Request an immediate on-demand IDR keyframe via RTCP PLI+FIR on the active video stream.
    /// Returns `true` if a live video stream was active and notified.
    pub fn request_hevc_keyframe(&self) -> bool {
        if let Some(ref rec) = self.recording {
            rec.request_keyframe();
            true
        } else if let Some(ref gate) = self.hid_gate
            && gate.has_video()
        {
            gate.request_keyframe();
            true
        } else {
            false
        }
    }

    /// Subscribe to live CoreDevice system audio RTP packets (`audio_udp`).
    ///
    /// Opens an audio-only `DisplayService` stream if no stream is active (reusing any active
    /// recording or video stream without tearing it down).
    pub async fn subscribe_audio_stream(
        &mut self,
    ) -> ProtocolResult<tokio::sync::broadcast::Receiver<LiveAudioPacket>> {
        self.ensure_live_media_tap(false).await?;
        if let Some(ref rec) = self.recording {
            Ok(rec.subscribe_audio())
        } else if let Some(ref gate) = self.hid_gate {
            Ok(gate.subscribe_audio())
        } else {
            Err(ProtocolError::Connection(
                "DisplayService audio tap unavailable".into(),
            ))
        }
    }

    /// Query DisplayService media stream status (returns JSON).
    pub async fn display_status(&mut self) -> ProtocolResult<serde_json::Value> {
        let timeout = self.io_timeout;
        with_io_timeout(timeout, "display_status", async {
            let mut disp: DisplayServiceClient<Box<dyn idevice::ReadWrite + 'static>> = self
                .tunnel
                .connect_service_with_timeout(&mut self.handshake, timeout)
                .await?;
            let val = disp.get_media_stream_server_status().await?;
            Ok(plist_to_json(&val))
        })
        .await
    }

    async fn open_ax_connection(&mut self, open_timeout: Duration) -> ProtocolResult<()> {
        let conn = match &mut self.tunnel {
            TunnelTransport::Adapter(handle) => {
                RemoteAxConnection::open(&self.handshake, handle, open_timeout).await?
            }
            TunnelTransport::TunneldIp(ip) => {
                RemoteAxConnection::open(&self.handshake, ip, open_timeout).await?
            }
        };
        self.ax_conn = Some(conn);
        Ok(())
    }

    /// Best-effort tightly bounded AX probe for preflight guards (`resolve_foreground_context`,
    /// `ensure_input_unlocked`, `probe_ax_lock_signal`).
    ///
    /// Enforces `timeout` strictly *inside* `ProtocolSession` and returns `ProtocolError::AxTimeout`
    /// on timeout so `IosCoreDeviceBackend`'s `SessionSlotGuard` is never cancelled and the
    /// healthy CDTunnel / `AppService` / `ScreenCapture` session is preserved. When an AX probe
    /// times out on an AX-unresponsive build, caches a negative cooldown (`AX_UNHEALTHY_COOLDOWN`)
    /// so subsequent probes fail fast in 0 ms.
    fn note_ax_timeout(&mut self) {
        let cooldown = self.ax_breaker.note_timeout_at(std::time::Instant::now());
        tracing::warn!(
            consecutive_timeouts = self.ax_breaker.consecutive_timeouts,
            ax_ever_succeeded = self.ax_breaker.ever_succeeded,
            cooldown_secs = cooldown.as_secs(),
            "AX timeout recorded; arming cooldown"
        );
    }

    fn clear_ax_unhealthy(&mut self) {
        self.ax_breaker.mark_succeeded();
    }

    /// Clear a transient app-specific AX timeout cooldown (e.g. leaving an infinite
    /// Metal/PencilKit canvas like Apple Freeform via `launch_app` or Home button) while
    /// preserving multi-minute exponential backoff on genuinely AX-broken builds.
    fn reset_transient_ax_cooldown(&mut self) {
        self.ax_breaker.reset_transient();
    }

    pub async fn read_ax_screen_probe(
        &mut self,
        max_age: Option<Duration>,
        timeout: Duration,
    ) -> ProtocolResult<(u64, AxScreen)> {
        self.sync_supervisor_invalidation();
        let now = std::time::Instant::now();
        if self.ax_breaker.is_unhealthy_at(now) {
            return Err(ProtocolError::AxTimeout(
                "AX probe skipped during recent AX-timeout cooldown".into(),
            ));
        }
        let current_ax_epoch = self.ax_invalidation_epoch.load(Ordering::Acquire);
        if current_ax_epoch != self.last_seen_ax_invalidation_epoch {
            self.last_seen_ax_invalidation_epoch = current_ax_epoch;
            self.invalidate_ax_cache().await;
        }
        let started = std::time::Instant::now();
        let deadline = started + timeout;
        let trip_breaker = should_trip_ax_circuit_breaker(timeout);
        if self
            .ax_conn
            .as_ref()
            .is_none_or(RemoteAxConnection::is_closed)
        {
            let rem = deadline.saturating_duration_since(std::time::Instant::now());
            if rem.is_zero() {
                if trip_breaker {
                    self.note_ax_timeout();
                }
                return Err(ProtocolError::AxTimeout(format!(
                    "AX probe budget ({} ms) exhausted before open",
                    timeout.as_millis()
                )));
            }
            if let Err(err) = self.open_ax_connection(rem).await {
                if matches!(err, ProtocolError::Timeout(_) | ProtocolError::AxTimeout(_)) {
                    if trip_breaker {
                        self.note_ax_timeout();
                    }
                    return Err(ProtocolError::AxTimeout(err.to_string()));
                }
                return Err(err);
            }
        }
        let rem = deadline.saturating_duration_since(std::time::Instant::now());
        if rem.is_zero() {
            if trip_breaker {
                self.ax_conn = None;
                self.note_ax_timeout();
            }
            return Err(ProtocolError::AxTimeout(format!(
                "AX probe budget ({} ms) exhausted after open",
                timeout.as_millis()
            )));
        }
        let conn = self.ax_conn.as_ref().unwrap();
        let read_res = tokio::time::timeout(
            rem,
            conn.read_screen_with_options(AxReadOptions {
                max_age,
                full: false,
                initial_dump_only: true,
                include_offscreen: false,
                raw: false,
                timeout: rem,
            }),
        )
        .await;
        match read_res {
            Ok(Ok((seq, mut screen))) => {
                self.clear_ax_unhealthy();
                self.enrich_ax_app_bundle_ids(&mut screen).await;
                Ok((seq, screen))
            }
            Ok(Err(err @ (ProtocolError::AxTimeout(_) | ProtocolError::Timeout(_)))) => {
                if trip_breaker {
                    self.ax_conn = None;
                    self.note_ax_timeout();
                }
                Err(ProtocolError::AxTimeout(err.to_string()))
            }
            Ok(Err(err)) => {
                self.ax_conn = None;
                Err(err)
            }
            Err(_) => {
                if trip_breaker {
                    self.ax_conn = None;
                    self.note_ax_timeout();
                }
                Err(ProtocolError::AxTimeout(format!(
                    "AX probe timed out after {} ms",
                    timeout.as_millis()
                )))
            }
        }
    }

    /// Read the foreground accessibility tree via persistent `remoteAXService` DTX connection.
    ///
    /// Self-heals stalled `axauditd` DTX streams: on `AxTimeout` / `Timeout` / `Io`, sends a
    /// best-effort `clientNeedsAccessibility:(false)`, drops and reopens `ax_conn`, and retries
    /// once with `full = false` (InitialDump-only fast pass) to avoid staying wedged.
    pub async fn read_ax_screen(
        &mut self,
        max_age: Option<Duration>,
        full: bool,
        include_offscreen: bool,
        raw: bool,
    ) -> ProtocolResult<(u64, AxScreen)> {
        self.sync_supervisor_invalidation();
        if self.ax_breaker.is_unhealthy_at(std::time::Instant::now()) {
            return Err(ProtocolError::AxTimeout(
                "AX read skipped during recent AX-timeout cooldown".into(),
            ));
        }
        let current_ax_epoch = self.ax_invalidation_epoch.load(Ordering::Acquire);
        if current_ax_epoch != self.last_seen_ax_invalidation_epoch {
            self.last_seen_ax_invalidation_epoch = current_ax_epoch;
            self.invalidate_ax_cache().await;
        }
        let prior_timeout_streak = self.ax_breaker.has_prior_timeout_streak();
        let open_timeout = if prior_timeout_streak {
            self.io_timeout.min(AX_REPROBE_FAST_TIMEOUT)
        } else {
            self.io_timeout.min(Duration::from_secs(8))
        };
        if self
            .ax_conn
            .as_ref()
            .is_none_or(RemoteAxConnection::is_closed)
        {
            if let Err(err) = self.open_ax_connection(open_timeout).await {
                if matches!(err, ProtocolError::Timeout(_) | ProtocolError::AxTimeout(_)) {
                    self.note_ax_timeout();
                    return Err(ProtocolError::AxTimeout(err.to_string()));
                }
                return Err(err);
            }
        }
        let read_timeout = if prior_timeout_streak {
            self.io_timeout.min(AX_REPROBE_FAST_TIMEOUT)
        } else {
            self.io_timeout
                .clamp(Duration::from_secs(6), Duration::from_secs(10))
        };
        let first = {
            let conn = self.ax_conn.as_ref().unwrap();
            match tokio::time::timeout(
                read_timeout,
                conn.read_screen(max_age, full, include_offscreen, raw),
            )
            .await
            {
                Ok(res) => res,
                Err(_) => Err(ProtocolError::AxTimeout(format!(
                    "read_ax_screen timed out after {:.1}s",
                    read_timeout.as_secs_f64()
                ))),
            }
        };
        let result = match first {
            Ok(ok) => Ok(ok),
            Err(
                err @ (ProtocolError::AxTimeout(_)
                | ProtocolError::Timeout(_)
                | ProtocolError::Io(_)),
            ) => {
                if prior_timeout_streak {
                    self.ax_conn = None;
                    self.note_ax_timeout();
                    return Err(ProtocolError::AxTimeout(err.to_string()));
                }
                tracing::warn!(
                    "read_ax_screen stalled ({err}); self-healing ax_conn and retrying with fast InitialDump pass"
                );
                if let Some(old_conn) = self.ax_conn.take() {
                    let _ =
                        tokio::time::timeout(Duration::from_millis(800), old_conn.unsubscribe())
                            .await;
                }
                if let Err(open_err) = self.open_ax_connection(open_timeout).await {
                    self.ax_conn = None;
                    self.note_ax_timeout();
                    return Err(ProtocolError::AxTimeout(open_err.to_string()));
                }
                let retry_timeout = self.io_timeout.min(Duration::from_secs(5));
                let conn = self.ax_conn.as_ref().unwrap();
                let retry = match tokio::time::timeout(
                    retry_timeout,
                    conn.read_screen(None, false, include_offscreen, raw),
                )
                .await
                {
                    Ok(res) => res,
                    Err(_) => Err(ProtocolError::AxTimeout(format!(
                        "read_ax_screen_retry timed out after {:.1}s",
                        retry_timeout.as_secs_f64()
                    ))),
                };
                if retry.is_err() {
                    // Never leave a known-stalled stream cached, and arm negative cooldown so
                    // best-effort preflight probes don't keep stalling subsequent actions.
                    self.ax_conn = None;
                    self.note_ax_timeout();
                }
                retry
            }
            Err(other) => Err(other),
        };
        let (seq, mut screen) = result?;
        self.clear_ax_unhealthy();
        self.enrich_ax_app_bundle_ids(&mut screen).await;
        Ok((seq, screen))
    }

    /// Fast `InitialDump`-only AX screen read skipping the second `Additional` pass when
    /// identifiers are unneeded. Enriches `AxAppInfo.bundle_id` from the bounded process cache.
    pub async fn read_ax_screen_fast(
        &mut self,
        max_age: Option<Duration>,
        include_offscreen: bool,
        raw: bool,
    ) -> ProtocolResult<(u64, AxScreen)> {
        self.sync_supervisor_invalidation();
        if self.ax_breaker.is_unhealthy_at(std::time::Instant::now()) {
            return Err(ProtocolError::AxTimeout(
                "AX fast read skipped during recent AX-timeout cooldown".into(),
            ));
        }
        let current_ax_epoch = self.ax_invalidation_epoch.load(Ordering::Acquire);
        if current_ax_epoch != self.last_seen_ax_invalidation_epoch {
            self.last_seen_ax_invalidation_epoch = current_ax_epoch;
            self.invalidate_ax_cache().await;
        }
        let prior_timeout_streak = self.ax_breaker.has_prior_timeout_streak();
        let open_timeout = if prior_timeout_streak {
            self.io_timeout.min(AX_REPROBE_FAST_TIMEOUT)
        } else {
            self.io_timeout.min(Duration::from_secs(8))
        };
        if self
            .ax_conn
            .as_ref()
            .is_none_or(RemoteAxConnection::is_closed)
        {
            if let Err(err) = self.open_ax_connection(open_timeout).await {
                if matches!(err, ProtocolError::Timeout(_) | ProtocolError::AxTimeout(_)) {
                    self.note_ax_timeout();
                    return Err(ProtocolError::AxTimeout(err.to_string()));
                }
                return Err(err);
            }
        }
        let read_timeout = if prior_timeout_streak {
            self.io_timeout.min(AX_REPROBE_FAST_TIMEOUT)
        } else {
            self.io_timeout.min(Duration::from_secs(8))
        };
        let conn = self.ax_conn.as_ref().unwrap();
        let res = conn
            .read_screen_with_options(AxReadOptions {
                max_age,
                full: false,
                initial_dump_only: true,
                include_offscreen,
                raw,
                timeout: read_timeout,
            })
            .await;
        let (seq, mut screen) = match res {
            Ok(pair) => {
                self.clear_ax_unhealthy();
                pair
            }
            Err(err @ (ProtocolError::AxTimeout(_) | ProtocolError::Timeout(_))) => {
                self.ax_conn = None;
                self.note_ax_timeout();
                return Err(err);
            }
            Err(other) => return Err(other),
        };
        self.enrich_ax_app_bundle_ids(&mut screen).await;
        Ok((seq, screen))
    }

    /// Execute a native RemoteAX action (e.g. [`AxAction::Press`], [`AxAction::Activate`])
    /// directly on an element identified by [`ObjKey`].
    pub async fn ax_perform_action(
        &mut self,
        key: ObjKey,
        action: AxAction,
        parameters: Option<plist::Value>,
    ) -> ProtocolResult<Option<KaValue>> {
        self.sync_supervisor_invalidation();
        let open_timeout = self.io_timeout.min(Duration::from_secs(12));
        if self
            .ax_conn
            .as_ref()
            .is_none_or(RemoteAxConnection::is_closed)
        {
            self.open_ax_connection(open_timeout).await?;
        }
        let timeout = self.io_timeout.min(Duration::from_secs(8));
        let conn = self.ax_conn.as_ref().unwrap();
        let answer = conn
            .perform_action(key, action, parameters, timeout)
            .await?;
        self.invalidate_ax_cache().await;
        Ok(answer)
    }

    /// Mutate an accessibility attribute (such as `ATTR_VALUE`) directly via RemoteAX.
    pub async fn ax_set_attribute(
        &mut self,
        key: ObjKey,
        attribute: i64,
        value: plist::Value,
    ) -> ProtocolResult<Option<KaValue>> {
        self.sync_supervisor_invalidation();
        let open_timeout = self.io_timeout.min(Duration::from_secs(12));
        if self
            .ax_conn
            .as_ref()
            .is_none_or(RemoteAxConnection::is_closed)
        {
            self.open_ax_connection(open_timeout).await?;
        }
        let timeout = self.io_timeout.min(Duration::from_secs(8));
        let conn = self.ax_conn.as_ref().unwrap();
        let answer = conn.set_attribute(key, attribute, value, timeout).await?;
        self.invalidate_ax_cache().await;
        Ok(answer)
    }

    /// Best-effort enrichment of `AxScreen.apps[*].bundle_id` using a bounded (2 s cap)
    /// `list_processes` + installed app path-prefix cache (60 s hit / 10 s miss TTL).
    async fn enrich_ax_app_bundle_ids(&mut self, screen: &mut AxScreen) {
        let now = std::time::Instant::now();
        let mut missing_pids: Vec<u32> = Vec::new();
        for app in &mut screen.apps {
            if app
                .bundle_id
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
            {
                continue;
            }
            let Ok(pid) = u32::try_from(app.pid) else {
                continue;
            };
            if let Some(cached) = self.process_bundle_cache.get_pid(pid, now) {
                if let Some(bid) = cached {
                    app.bundle_id = Some(bid.to_owned());
                }
            } else if !missing_pids.contains(&pid) {
                missing_pids.push(pid);
            }
        }
        if missing_pids.is_empty() {
            return;
        }

        let lookup_timeout = self.io_timeout.min(PROCESS_BUNDLE_RESOLVE_TIMEOUT);
        let procs = match tokio::time::timeout(lookup_timeout, async {
            let client = self.ensure_app_service_client(lookup_timeout).await?;
            client
                .list_processes()
                .await
                .map_err(ProtocolError::Idevice)
        })
        .await
        {
            Ok(Ok(procs)) => procs,
            _ => {
                self.app_service_client = None;
                for pid in missing_pids {
                    self.process_bundle_cache.insert_pid(pid, None, now);
                }
                return;
            }
        };

        let mut exe_by_pid: HashMap<u32, String> = HashMap::new();
        for proc_tok in procs {
            if missing_pids.contains(&proc_tok.pid)
                && let Some(url) = proc_tok.executable_url
                && !url.relative.is_empty()
            {
                exe_by_pid.insert(proc_tok.pid, url.relative);
            }
        }

        let need_app_paths = exe_by_pid
            .values()
            .any(|exe| !exe.contains("/SpringBoard.app/") && !exe.ends_with("/SpringBoard"));
        if need_app_paths && self.process_bundle_cache.get_app_paths(now).is_none() {
            if let Ok(mut app_client) = self
                .tunnel
                .connect_service_with_timeout::<AppServiceClient<Box<dyn idevice::ReadWrite + 'static>>>(
                    &mut self.handshake,
                    lookup_timeout,
                )
                .await
                && let Ok(StreamCollectOutcome::Complete(apps)) = collect_stream_with_timeouts(
                    app_client.stream_apps(false, true, true, true, true),
                    lookup_timeout,
                    lookup_timeout,
                    "enrich_ax_app_bundle_ids(stream_apps)",
                )
                .await
            {
                let paths: Vec<(String, String)> = apps
                    .into_iter()
                    .filter(|a| !a.path.is_empty() && !a.bundle_identifier.is_empty())
                    .map(|a| (a.path, a.bundle_identifier))
                    .collect();
                self.process_bundle_cache.set_app_paths(paths, now);
            }
        }

        let app_paths = self
            .process_bundle_cache
            .get_app_paths(now)
            .unwrap_or(&[])
            .to_vec();
        for pid in missing_pids {
            let resolved = exe_by_pid
                .get(&pid)
                .and_then(|exe| resolve_bundle_id_from_exe_path(exe, &app_paths));
            self.process_bundle_cache
                .insert_pid(pid, resolved.clone(), now);
        }

        for app in &mut screen.apps {
            if app
                .bundle_id
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
            {
                continue;
            }
            if let Ok(pid) = u32::try_from(app.pid)
                && let Some(Some(bid)) = self.process_bundle_cache.get_pid(pid, now)
            {
                app.bundle_id = Some(bid.to_owned());
            }
        }
    }

    /// Optional CoreDevice 699.2 (iOS 27.3+) `fetchddimetadata` RPC with clean `Ok(None)`
    /// fallback on iOS <27.3.
    pub async fn fetch_ddi_metadata_coredevice(
        &mut self,
    ) -> ProtocolResult<Option<serde_json::Value>> {
        if !self.coredevice_push_capabilities().fetch_ddi_metadata {
            return Ok(None);
        }
        let timeout = self.io_timeout.min(Duration::from_secs(8));
        match self
            .invoke_device_info_cached(
                COREDEVICE_FEATURE_FETCH_DDI_METADATA,
                plist::Dictionary::new(),
                timeout,
            )
            .await
        {
            Ok(val) => Ok(Some(plist_to_json(&val))),
            Err(err) => {
                debug!("CoreDevice fetchddimetadata unavailable ({err}); returning None");
                Ok(None)
            }
        }
    }

    /// Optional CoreDevice 699.2 (iOS 27.3+) `dtmotiond` shake simulation (`simulateshake`),
    /// returning `Ok(false)` on iOS <27.3 so callers fall back cleanly.
    pub async fn simulate_shake_coredevice(&mut self) -> ProtocolResult<bool> {
        if !self.coredevice_push_capabilities().motion_service {
            return Ok(false);
        }
        let timeout = self.io_timeout.min(Duration::from_secs(6));
        let Ok(mut svc) = self.open_core_device_service(DTMOTIOND_SERVICE).await else {
            return Ok(false);
        };
        match with_io_timeout(timeout, "dtmotiond_simulateshake", async {
            svc.invoke_with_plist(DTMOTIOND_FEATURE_SIMULATE_SHAKE, plist::Dictionary::new())
                .await
                .map_err(ProtocolError::Idevice)
        })
        .await
        {
            Ok(_) => Ok(true),
            Err(err) => {
                debug!("dtmotiond simulateshake unavailable ({err})");
                Ok(false)
            }
        }
    }

    /// Optional CoreDevice 699.2 (iOS 27.3+) `dtmotiond` orientation control (`orientationcontrol`),
    /// returning `Ok(false)` on iOS <27.3 so callers fall back to `OrientationServiceClient`.
    pub async fn set_orientation_coredevice(
        &mut self,
        orientation: Orientation,
    ) -> ProtocolResult<bool> {
        if !self.coredevice_push_capabilities().motion_service {
            return Ok(false);
        }
        let timeout = self.io_timeout.min(Duration::from_secs(6));
        let Ok(mut svc) = self.open_core_device_service(DTMOTIOND_SERVICE).await else {
            return Ok(false);
        };
        let orientation_wire = match orientation {
            Orientation::Portrait => "portrait",
            Orientation::LandscapeRight => "landscape_right",
            Orientation::PortraitUpsideDown => "portrait_upside_down",
            Orientation::LandscapeLeft => "landscape_left",
        };
        let mut args = plist::Dictionary::new();
        args.insert(
            "orientation".into(),
            plist::Value::String(orientation_wire.to_owned()),
        );
        match with_io_timeout(timeout, "dtmotiond_orientationcontrol", async {
            svc.invoke_with_plist(DTMOTIOND_FEATURE_ORIENTATION_CONTROL, args)
                .await
                .map_err(ProtocolError::Idevice)
        })
        .await
        {
            Ok(_) => Ok(true),
            Err(err) => {
                debug!("dtmotiond orientationcontrol unavailable ({err})");
                Ok(false)
            }
        }
    }

    /// Read structured active Dynamic Island and Lock Screen Live Activities from the
    /// foreground accessibility tree, correlating owning bundle IDs from recent buffered
    /// `chronod` / `SpringBoard` syslog entries when available.
    pub async fn live_activities(&mut self) -> ProtocolResult<Vec<LiveActivityInfo>> {
        let (_gen, screen) = self
            .read_ax_screen(Some(Duration::from_millis(250)), false, false, false)
            .await?;
        let recent_syslog = self.syslog.buffer.lock().await.read(&SyslogFilter {
            processes: vec![
                "chronod".to_owned(),
                "SpringBoard".to_owned(),
                "liveactivitiesd".to_owned(),
            ],
            max: Some(64),
            ..Default::default()
        });
        Ok(extract_live_activities(&screen, &recent_syslog))
    }

    /// Upload a local file to the iPhone via CoreDevice FileService or USB AFC.
    pub async fn push_file(
        &mut self,
        local_path: &Path,
        remote_path: &str,
        domain: FileDomain,
        identifier: Option<&str>,
        transport: FileTransport,
    ) -> ProtocolResult<u64> {
        let clean_remote = sanitize_remote_path(remote_path)?;
        let data = tokio::fs::read(local_path).await?;
        let size = data.len() as u64;
        if size > 512 * 1024 * 1024 {
            return Err(ProtocolError::InvalidArgument(
                "file exceeds 512 MiB limit".to_string(),
            ));
        }

        let transfer_timeout = self.io_timeout.max(Duration::from_secs(60));
        match transport {
            FileTransport::Afc => {
                let usb_probe_timeout = transfer_timeout.min(Duration::from_secs(5));
                with_io_timeout(transfer_timeout, "push_file(afc)", async {
                    let mut afc = if let Some(provider) = self.usb_provider.as_ref() {
                        match tokio::time::timeout(usb_probe_timeout, AfcClient::connect(provider))
                            .await
                        {
                            Ok(Ok(client)) => client,
                            Ok(Err(usb_err)) => {
                                debug!(
                                    "USB AFC connect failed ({usb_err}); falling back to RSD shim"
                                );
                                self.tunnel
                                    .connect_service_with_timeout::<AfcClient>(
                                        &mut self.handshake,
                                        transfer_timeout,
                                    )
                                    .await?
                            }
                            Err(_) => {
                                debug!("USB AFC connect timed out; falling back to RSD shim");
                                self.tunnel
                                    .connect_service_with_timeout::<AfcClient>(
                                        &mut self.handshake,
                                        transfer_timeout,
                                    )
                                    .await?
                            }
                        }
                    } else {
                        self.tunnel
                            .connect_service_with_timeout::<AfcClient>(
                                &mut self.handshake,
                                transfer_timeout,
                            )
                            .await?
                    };
                    if let Some(parent) = Path::new(&clean_remote).parent() {
                        let p_str = parent.to_string_lossy();
                        if !p_str.is_empty() && p_str != "/" {
                            let _ = afc.mk_dir(p_str.as_ref()).await;
                        }
                    }
                    let mut fd = afc.open(&clean_remote, AfcFopenMode::WrOnly).await?;
                    fd.write_all(&data).await?;
                    fd.close().await?;
                    Ok(size)
                })
                .await
            }
            FileTransport::Coredevice => {
                let metadata = tokio::fs::metadata(local_path).await?;
                let file_mode = coredevice_file_mode_from_metadata(&metadata);
                self.push_file_coredevice(&clean_remote, &data, file_mode, domain, identifier)
                    .await?;
                Ok(size)
            }
        }
    }

    async fn push_file_coredevice(
        &mut self,
        clean_remote: &str,
        data: &[u8],
        file_mode: u64,
        domain: FileDomain,
        identifier: Option<&str>,
    ) -> ProtocolResult<()> {
        const FILE_SERVICE_CONTROL: &str = "com.apple.coredevice.fileservice.control";
        // Darwin `open(2)` flags: O_WRONLY (0x0001) | O_CREAT (0x0200) | O_TRUNC (0x0400).
        const DARWIN_O_WRONLY_CREAT_TRUNC: i64 = 0x0601;
        const CHUNK_SIZE: usize = 512 * 1024;

        let ctrl_port = self
            .handshake
            .services
            .get(FILE_SERVICE_CONTROL)
            .map(|s| s.port)
            .ok_or_else(|| ProtocolError::Service {
                service: FILE_SERVICE_CONTROL.to_string(),
                message: "control port not found in RSD handshake".to_string(),
            })?;
        let rpc_timeout = self.io_timeout;
        let stream = self
            .tunnel
            .connect_port_with_timeout(ctrl_port, rpc_timeout)
            .await?;
        let mut xpc_client = with_io_timeout(rpc_timeout, "push_file(handshake)", async {
            let mut client = RemoteXpcClient::new(stream).await?;
            client.do_handshake().await?;
            Ok(client)
        })
        .await?;

        async fn fs_rpc(
            xpc_client: &mut RemoteXpcClient<Box<dyn idevice::ReadWrite + 'static>>,
            req: xpc::Dictionary,
            timeout: Duration,
        ) -> ProtocolResult<plist::Dictionary> {
            with_io_timeout(timeout, "fileservice.control", async {
                xpc_client
                    .send_object(xpc::XPCObject::Dictionary(req), true)
                    .await?;
                let reply = xpc_client.recv_any().await?;
                let dict = reply
                    .into_dictionary()
                    .ok_or_else(|| ProtocolError::Service {
                        service: FILE_SERVICE_CONTROL.to_string(),
                        message: "expected dictionary reply from fileservice.control".to_string(),
                    })?;
                if dict.contains_key("EncodedError") {
                    let detail = dict
                        .get("LocalizedDescription")
                        .and_then(plist::Value::as_string)
                        .map(ToString::to_string)
                        .unwrap_or_else(|| format!("{:?}", dict.get("EncodedError")));
                    return Err(ProtocolError::Service {
                        service: FILE_SERVICE_CONTROL.to_string(),
                        message: detail,
                    });
                }
                Ok(dict)
            })
            .await
        }

        let mut create_req = xpc::Dictionary::new();
        create_req.insert("Cmd".into(), xpc::XPCObject::String("CreateSession".into()));
        create_req.insert(
            "Domain".into(),
            xpc::XPCObject::UInt64(domain.to_idevice_domain().as_u64()),
        );
        create_req.insert(
            "Identifier".into(),
            xpc::XPCObject::String(identifier.unwrap_or("").to_string()),
        );
        create_req.insert("Session".into(), xpc::XPCObject::String(String::new()));
        create_req.insert("User".into(), xpc::XPCObject::String("mobile".into()));
        let session_reply = fs_rpc(&mut xpc_client, create_req, rpc_timeout).await?;
        let session_id = session_reply
            .get("NewSessionID")
            .and_then(plist::Value::as_string)
            .ok_or_else(|| ProtocolError::Service {
                service: FILE_SERVICE_CONTROL.to_string(),
                message: "CreateSession reply missing NewSessionID".to_string(),
            })?
            .to_string();

        let owner = coredevice_mobile_owner(domain);
        let mobile_ownership = owner.is_some();

        // Create parent subdirectories with explicit 0o755 mode (omitting UInt64 Mode causes
        // dtfileserviced to create 0o000 directories) and ensure mobile:mobile ownership.
        for prefix in coredevice_parent_dir_prefixes(clean_remote) {
            let mkdir_req =
                build_coredevice_create_dir_request(&prefix, COREDEVICE_DIR_MODE, &session_id);
            match fs_rpc(&mut xpc_client, mkdir_req, rpc_timeout).await {
                Ok(_) => {
                    if owner.is_some() {
                        let set_dir_req = build_coredevice_set_attributes_request(
                            &prefix,
                            COREDEVICE_DIR_MODE,
                            owner,
                            &session_id,
                        );
                        fs_rpc(&mut xpc_client, set_dir_req, rpc_timeout).await?;
                    }
                }
                Err(_) => {
                    let get_req = build_coredevice_get_attributes_request(&prefix, &session_id);
                    if let Ok(attr_reply) = fs_rpc(&mut xpc_client, get_req, rpc_timeout).await
                        && let Some(attrs_bytes) =
                            attr_reply.get("Attributes").and_then(plist::Value::as_data)
                        && let Some(repair) =
                            coredevice_existing_dir_repair_attrs(attrs_bytes, mobile_ownership)
                    {
                        let set_dir_req = build_coredevice_set_attributes_request(
                            &prefix,
                            repair.permissions,
                            repair.owner,
                            &session_id,
                        );
                        if let Err(err) = fs_rpc(&mut xpc_client, set_dir_req, rpc_timeout).await {
                            debug!(
                                "coredevice SetAttributes repair skipped for parent dir {prefix}: {err}"
                            );
                        }
                    }
                }
            }
        }

        let open_req = build_coredevice_open_file_request(
            clean_remote,
            DARWIN_O_WRONLY_CREAT_TRUNC,
            file_mode,
            &session_id,
        );
        let open_reply = fs_rpc(&mut xpc_client, open_req, rpc_timeout).await?;
        let fd = open_reply
            .get("FileDescriptor")
            .and_then(|v| {
                v.as_signed_integer()
                    .or_else(|| v.as_unsigned_integer().map(|u| u as i64))
            })
            .ok_or_else(|| ProtocolError::Service {
                service: FILE_SERVICE_CONTROL.to_string(),
                message: "OpenFile reply missing FileDescriptor".to_string(),
            })?;

        let write_result: ProtocolResult<()> = async {
            let mut offset: u64 = 0;
            for chunk in data.chunks(CHUNK_SIZE) {
                let mut write_req = xpc::Dictionary::new();
                write_req.insert(
                    "Cmd".into(),
                    xpc::XPCObject::String("FileSystemOperation".into()),
                );
                write_req.insert(
                    "OperationType".into(),
                    xpc::XPCObject::String("WriteFile".into()),
                );
                write_req.insert("FileDescriptor".into(), xpc::XPCObject::Int64(fd));
                write_req.insert("Offset".into(), xpc::XPCObject::UInt64(offset));
                write_req.insert("FileData".into(), xpc::XPCObject::Data(chunk.to_vec()));
                write_req.insert(
                    "SessionID".into(),
                    xpc::XPCObject::String(session_id.clone()),
                );
                fs_rpc(&mut xpc_client, write_req, rpc_timeout).await?;
                offset += chunk.len() as u64;
            }
            Ok(())
        }
        .await;

        let mut close_req = xpc::Dictionary::new();
        close_req.insert(
            "Cmd".into(),
            xpc::XPCObject::String("FileSystemOperation".into()),
        );
        close_req.insert(
            "OperationType".into(),
            xpc::XPCObject::String("CloseFile".into()),
        );
        close_req.insert("FileDescriptor".into(), xpc::XPCObject::Int64(fd));
        close_req.insert(
            "SessionID".into(),
            xpc::XPCObject::String(session_id.clone()),
        );
        let close_res = fs_rpc(&mut xpc_client, close_req, rpc_timeout).await;

        write_result?;
        close_res?;

        // dtfileserviced OpenFile creates files owned by uid=0 even when CreateSession passes
        // User="mobile", and POSIX open(O_CREAT|O_TRUNC) preserves stale mode/owner on overwrite.
        let set_file_req =
            build_coredevice_set_attributes_request(clean_remote, file_mode, owner, &session_id);
        fs_rpc(&mut xpc_client, set_file_req, rpc_timeout).await?;
        Ok(())
    }

    /// Download a file from the iPhone via CoreDevice FileService or USB AFC.
    pub async fn pull_file(
        &mut self,
        remote_path: &str,
        local_path: &Path,
        overwrite: bool,
        domain: FileDomain,
        identifier: Option<&str>,
        transport: FileTransport,
    ) -> ProtocolResult<u64> {
        let clean_remote = sanitize_remote_path(remote_path)?;
        if local_path.exists() && !overwrite {
            return Err(ProtocolError::InvalidArgument(format!(
                "destination already exists (pass overwrite=true): {}",
                local_path.display()
            )));
        }

        let timeout = self.io_timeout;
        let transfer_timeout = timeout.max(Duration::from_secs(60));
        let bytes = match transport {
            FileTransport::Afc => {
                let usb_probe_timeout = transfer_timeout.min(Duration::from_secs(5));
                with_io_timeout(transfer_timeout, "pull_file(afc)", async {
                    let mut afc = if let Some(provider) = self.usb_provider.as_ref() {
                        match tokio::time::timeout(usb_probe_timeout, AfcClient::connect(provider))
                            .await
                        {
                            Ok(Ok(client)) => client,
                            Ok(Err(usb_err)) => {
                                debug!(
                                    "USB AFC connect failed ({usb_err}); falling back to RSD shim"
                                );
                                self.tunnel
                                    .connect_service_with_timeout::<AfcClient>(
                                        &mut self.handshake,
                                        transfer_timeout,
                                    )
                                    .await?
                            }
                            Err(_) => {
                                debug!("USB AFC connect timed out; falling back to RSD shim");
                                self.tunnel
                                    .connect_service_with_timeout::<AfcClient>(
                                        &mut self.handshake,
                                        transfer_timeout,
                                    )
                                    .await?
                            }
                        }
                    } else {
                        self.tunnel
                            .connect_service_with_timeout::<AfcClient>(
                                &mut self.handshake,
                                transfer_timeout,
                            )
                            .await?
                    };
                    let mut fd = afc.open(&clean_remote, AfcFopenMode::RdOnly).await?;
                    let mut buf = Vec::new();
                    fd.read_to_end(&mut buf).await?;
                    fd.close().await?;
                    Ok(buf)
                })
                .await?
            }
            FileTransport::Coredevice => {
                let mut fs: FileServiceClient<Box<dyn idevice::ReadWrite + 'static>> = self
                    .tunnel
                    .connect_service_with_timeout(&mut self.handshake, timeout)
                    .await?;
                let ident = identifier.unwrap_or("");
                with_io_timeout(timeout, "pull_file(create_session)", async {
                    fs.create_session(domain.to_idevice_domain(), ident).await?;
                    Ok(())
                })
                .await?;
                let data_port = self
                    .handshake
                    .services
                    .get("com.apple.coredevice.fileservice.data")
                    .or_else(|| {
                        self.handshake
                            .services
                            .get("com.apple.coredevice.fileservice.control")
                    })
                    .map(|s| s.port)
                    .ok_or_else(|| ProtocolError::Service {
                        service: "fileservice".to_string(),
                        message: "data port not found in RSD handshake".to_string(),
                    })?;
                let mut tunnel_clone = self.tunnel.clone();
                with_io_timeout(transfer_timeout, "pull_file(retrieve)", async {
                    fs.retrieve_file(&clean_remote, || async move {
                        tunnel_clone
                            .connect_port_with_timeout(data_port, timeout)
                            .await
                            .map_err(|e| idevice::IdeviceError::InternalError(e.to_string()))
                    })
                    .await
                    .map_err(ProtocolError::Idevice)
                })
                .await?
            }
        };

        if let Some(parent) = local_path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        tokio::fs::write(local_path, &bytes).await?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = tokio::fs::set_permissions(local_path, std::fs::Permissions::from_mode(0o600))
                .await;
        }
        Ok(bytes.len() as u64)
    }

    /// Start background system log capture via USB `OsTraceRelayClient` or Wi-Fi RSD
    /// (`com.apple.os_trace_relay.shim.remote`).
    pub async fn start_syslog(&mut self, pid: Option<u32>) -> ProtocolResult<SyslogStatus> {
        let timeout = self.io_timeout;
        let usb_probe_timeout = (timeout / 2).min(Duration::from_secs(5));
        let mut rx = with_io_timeout(timeout, "start_syslog", async {
            let client = if let Some(provider) = self.usb_provider.as_ref() {
                match tokio::time::timeout(usb_probe_timeout, OsTraceRelayClient::connect(provider))
                    .await
                {
                    Ok(Ok(client)) => client,
                    Ok(Err(usb_err)) => {
                        debug!(
                            "USB OsTraceRelay connect failed ({usb_err}); falling back to RSD shim"
                        );
                        self.tunnel
                            .connect_service_with_timeout::<OsTraceRelayClient>(
                                &mut self.handshake,
                                timeout,
                            )
                            .await?
                    }
                    Err(_) => {
                        debug!("USB OsTraceRelay connect timed out; falling back to RSD shim");
                        self.tunnel
                            .connect_service_with_timeout::<OsTraceRelayClient>(
                                &mut self.handshake,
                                timeout,
                            )
                            .await?
                    }
                }
            } else {
                self.tunnel
                    .connect_service_with_timeout::<OsTraceRelayClient>(
                        &mut self.handshake,
                        timeout,
                    )
                    .await?
            };
            client
                .start_trace(pid)
                .await
                .map_err(ProtocolError::Idevice)
        })
        .await?;
        let buf = Arc::clone(&self.syslog.buffer);
        buf.lock().await.set_running(true);
        let task = tokio::spawn(async move {
            loop {
                match rx.next().await {
                    Ok(log) => {
                        buf.lock().await.push_os_trace(log);
                    }
                    Err(err) => {
                        debug!("OsTraceRelay stream ended: {err}");
                        break;
                    }
                }
            }
            buf.lock().await.set_running(false);
        });
        self.syslog.attach_task(task);
        Ok(self.syslog.buffer.lock().await.status())
    }

    pub async fn read_syslog(&self, filter: &SyslogFilter) -> Vec<SyslogEntry> {
        self.syslog.buffer.lock().await.read(filter)
    }

    pub async fn stop_syslog(&mut self) -> SyslogStatus {
        self.syslog.stop().await;
        self.syslog.buffer.lock().await.status()
    }

    pub async fn syslog_status(&self) -> SyslogStatus {
        self.syslog.buffer.lock().await.status()
    }

    /// Verify whether `remoteAXService` is advertised on the connected device.
    pub fn supports_remote_ax(&self) -> bool {
        self.handshake.services.contains_key(REMOTE_AX_SERVICE)
    }

    async fn open_webinspector_stream(
        &mut self,
    ) -> ProtocolResult<Box<dyn idevice::ReadWrite + 'static>> {
        let (is_rsd_shim, port) = if let Some(svc) =
            self.handshake.services.get(WEBINSPECTOR_RSD_SERVICE)
        {
            (true, svc.port)
        } else if let Some(svc) = self.handshake.services.get(WEBINSPECTOR_SERVICE) {
            (false, svc.port)
        } else {
            return Err(ProtocolError::Service {
                    service: WEBINSPECTOR_SERVICE.to_string(),
                    message: "WebInspector service not advertised in RSD handshake (enable Settings > Apps > Safari > Advanced > Web Inspector on the iPhone)".to_string(),
                });
        };
        let timeout = self.io_timeout.min(Duration::from_secs(10));
        let raw_stream = self.tunnel.connect_port_with_timeout(port, timeout).await?;
        if is_rsd_shim {
            let mut idev = idevice::Idevice::new(raw_stream, CLIENT_LABEL);
            with_io_timeout(timeout, "webinspector_rsd_checkin", async {
                idev.rsd_checkin().await.map_err(ProtocolError::from)
            })
            .await
            .map_err(|e| ProtocolError::Service {
                service: WEBINSPECTOR_RSD_SERVICE.to_string(),
                message: format!("RSDCheckin failed for WebInspector shim: {e}"),
            })?;
            return idev.get_socket().ok_or_else(|| ProtocolError::Service {
                service: WEBINSPECTOR_RSD_SERVICE.to_string(),
                message: "WebInspector socket missing after RSDCheckin".to_string(),
            });
        }
        Ok(raw_stream)
    }

    /// Enumerate inspectable Safari / `WKWebView` applications and page targets via
    /// `com.apple.webinspector`.
    pub async fn webview_targets(
        &mut self,
    ) -> ProtocolResult<(Vec<WebInspectorApp>, Vec<WebViewTarget>)> {
        let timeout = self.io_timeout.min(Duration::from_secs(10));
        let mut stream = self.open_webinspector_stream().await?;
        run_webinspector_list_over_stream(&mut stream, timeout).await
    }

    /// Evaluate a JavaScript expression inside an inspectable Safari / `WKWebView` page target
    /// via `com.apple.webinspector` CDP `Runtime.evaluate`.
    pub async fn webview_eval(
        &mut self,
        app_id: Option<&str>,
        page_id: Option<u64>,
        expression: &str,
        await_promise: bool,
    ) -> ProtocolResult<CdpEvalResult> {
        let timeout = self.io_timeout;
        let mut stream = self.open_webinspector_stream().await?;
        run_webinspector_eval_over_stream(
            &mut stream,
            app_id,
            page_id,
            expression,
            await_promise,
            timeout,
        )
        .await
    }

    /// Deep WebView inspection supporting `"dom"`, `"console"`, and `"network"` over
    /// `com.apple.webinspector`.
    pub async fn webview_inspect_rich(
        &mut self,
        mode: &str,
        bundle_id: Option<&str>,
        arg: Option<&str>,
        collect_ms: u64,
    ) -> ProtocolResult<serde_json::Value> {
        let collect_dur = Duration::from_millis(collect_ms.clamp(50, 30_000));
        let timeout = self.io_timeout.max(collect_dur + Duration::from_secs(5));
        let mut stream = self.open_webinspector_stream().await?;
        run_webinspector_inspect_rich_over_stream(
            &mut stream,
            mode,
            bundle_id,
            arg,
            collect_ms,
            timeout,
        )
        .await
    }

    async fn open_afc_client(&mut self, timeout: Duration) -> ProtocolResult<AfcClient> {
        let usb_probe_timeout = timeout.min(Duration::from_secs(5));
        if let Some(provider) = self.usb_provider.as_ref() {
            match tokio::time::timeout(usb_probe_timeout, AfcClient::connect(provider)).await {
                Ok(Ok(client)) => return Ok(client),
                Ok(Err(usb_err)) => {
                    debug!("USB AFC connect failed ({usb_err}); falling back to RSD shim");
                }
                Err(_) => {
                    debug!("USB AFC connect timed out; falling back to RSD shim");
                }
            }
        }
        self.tunnel
            .connect_service_with_timeout::<AfcClient>(&mut self.handshake, timeout)
            .await
    }

    async fn open_installation_proxy(
        &mut self,
        timeout: Duration,
    ) -> ProtocolResult<InstallationProxyRsdOrUsb> {
        let usb_probe_timeout = timeout.min(Duration::from_secs(5));
        if let Some(provider) = self.usb_provider.as_ref() {
            match tokio::time::timeout(
                usb_probe_timeout,
                InstallationProxyRsdOrUsb::connect(provider),
            )
            .await
            {
                Ok(Ok(client)) => return Ok(client),
                Ok(Err(usb_err)) => {
                    debug!(
                        "USB installation_proxy connect failed ({usb_err}); falling back to RSD shim"
                    );
                }
                Err(_) => {
                    debug!("USB installation_proxy connect timed out; falling back to RSD shim");
                }
            }
        }
        self.tunnel
            .connect_service_with_timeout::<InstallationProxyRsdOrUsb>(&mut self.handshake, timeout)
            .await
    }

    async fn open_pcapd_client(&mut self, timeout: Duration) -> ProtocolResult<PcapdClient> {
        let usb_probe_timeout = timeout.min(Duration::from_secs(5));
        if let Some(provider) = self.usb_provider.as_ref() {
            match tokio::time::timeout(usb_probe_timeout, PcapdClient::connect(provider)).await {
                Ok(Ok(client)) => return Ok(client),
                Ok(Err(usb_err)) => {
                    debug!("USB pcapd connect failed ({usb_err}); falling back to RSD shim");
                }
                Err(_) => {
                    debug!("USB pcapd connect timed out; falling back to RSD shim");
                }
            }
        }
        self.tunnel
            .connect_service_with_timeout::<PcapdClient>(&mut self.handshake, timeout)
            .await
    }

    async fn open_dvt_remote_server(
        &mut self,
        timeout: Duration,
    ) -> ProtocolResult<RemoteServerClient<Box<dyn idevice::ReadWrite + 'static>>> {
        match self
            .tunnel
            .connect_service_with_timeout::<RemoteServerClient<Box<dyn idevice::ReadWrite + 'static>>>(
                &mut self.handshake,
                timeout,
            )
            .await
        {
            Ok(client) => Ok(client),
            Err(rsd_err) => {
                if let Some(provider) = self.usb_provider.as_ref() {
                    debug!(
                        "RSD DVT RemoteServerClient failed ({rsd_err}); trying USB instruments fallback"
                    );
                    with_io_timeout(timeout, "dvt_remote_server(usb)", async {
                        RemoteServerClient::connect(provider)
                            .await
                            .map_err(ProtocolError::Idevice)
                    })
                    .await
                } else {
                    Err(rsd_err)
                }
            }
        }
    }

    /// Resolve the target iOS bundle identifier for a web or custom-scheme URL **without**
    /// launching the application (uses built-in scheme mappings first, then queries
    /// `installation_proxy` `CFBundleURLTypes` for custom third-party URL schemes).
    pub async fn resolve_url_bundle(
        &mut self,
        url: &str,
        bundle_id: Option<&str>,
    ) -> ProtocolResult<Option<String>> {
        let _ = validate_url(url)?;
        match resolve_url_target_app(url, bundle_id, None) {
            Ok(target) => Ok(Some(target.bundle_id)),
            Err(_) if bundle_id.map(str::trim).is_none_or(str::is_empty) => {
                let lookup_timeout = self.io_timeout;
                let scheme_map = with_io_timeout(
                    lookup_timeout,
                    "resolve_url_bundle(lookup_schemes)",
                    async {
                        let mut proxy = self.open_installation_proxy(lookup_timeout).await?;
                        proxy.lookup_url_schemes().await
                    },
                )
                .await?;
                Ok(resolve_url_target_app(url, None, Some(&scheme_map))
                    .ok()
                    .map(|t| t.bundle_id))
            }
            Err(err) => Err(err),
        }
    }

    /// Open a web or custom-scheme deep link URL on the iPhone via CoreDevice
    /// `com.apple.coredevice.feature.launchapplication` with `options.payloadURL.relative`.
    ///
    /// Resolves built-in schemes locally and falls back to `installation_proxy` `Lookup`
    /// (`CFBundleURLTypes`) for custom third-party URL schemes when `bundle_id` is omitted.
    /// Returns `(resolved_bundle_id, pid)`.
    pub async fn open_url(
        &mut self,
        url: &str,
        bundle_id: Option<&str>,
    ) -> ProtocolResult<(String, u32)> {
        let _ = validate_url(url)?;
        let resolved_bundle = match self.resolve_url_bundle(url, bundle_id).await? {
            Some(bid) => bid,
            None => {
                let (_, scheme) = validate_url(url)?;
                return Err(ProtocolError::InvalidArgument(format!(
                    "No installed iOS application registered custom URL scheme {scheme:?}; pass an explicit bundle_id."
                )));
            }
        };
        let resolved = resolve_url_target_app(url, Some(&resolved_bundle), None)?;

        self.ensure_unlocked("open_url").await?;
        let timeout = self.io_timeout;

        let mut platform_opts_xml = Vec::new();
        plist::to_writer_xml(
            &mut platform_opts_xml,
            &plist::Value::Dictionary(plist::Dictionary::new()),
        )?;

        let mut bundle_spec = plist::Dictionary::new();
        bundle_spec.insert(
            "_0".into(),
            plist::Value::String(resolved.bundle_id.clone()),
        );
        let mut app_spec = plist::Dictionary::new();
        app_spec.insert(
            "bundleIdentifier".into(),
            plist::Value::Dictionary(bundle_spec),
        );

        let mut user_dict = plist::Dictionary::new();
        user_dict.insert("active".into(), plist::Value::Boolean(true));

        let mut payload_url = plist::Dictionary::new();
        payload_url.insert(
            "relative".into(),
            plist::Value::String(resolved.url.clone()),
        );

        let mut options = plist::Dictionary::new();
        options.insert("arguments".into(), plist::Value::Array(Vec::new()));
        options.insert(
            "environmentVariables".into(),
            plist::Value::Dictionary(plist::Dictionary::new()),
        );
        options.insert(
            "standardIOUsesPseudoterminals".into(),
            plist::Value::Boolean(true),
        );
        options.insert("startStopped".into(), plist::Value::Boolean(false));
        options.insert("terminateExisting".into(), plist::Value::Boolean(false));
        options.insert("user".into(), plist::Value::Dictionary(user_dict));
        options.insert(
            "platformSpecificOptions".into(),
            plist::Value::Data(platform_opts_xml),
        );
        options.insert("payloadURL".into(), plist::Value::Dictionary(payload_url));

        let mut root_plist = plist::Dictionary::new();
        root_plist.insert(
            "applicationSpecifier".into(),
            plist::Value::Dictionary(app_spec),
        );
        root_plist.insert("options".into(), plist::Value::Dictionary(options));

        let req_xpc: xpc::XPCObject = plist::Value::Dictionary(root_plist).into();
        let mut req_dict = req_xpc
            .to_dictionary()
            .ok_or_else(|| ProtocolError::Service {
                service: "com.apple.coredevice.appservice".to_owned(),
                message: "failed to encode launchapplication XPC dictionary".to_owned(),
            })?;
        req_dict.insert(
            "standardIOIdentifiers".into(),
            xpc::Dictionary::new().into(),
        );

        let pid_res = with_io_timeout(timeout, "open_url", async {
            let mut svc = self
                .open_core_device_service("com.apple.coredevice.appservice")
                .await?;
            let reply = svc
                .invoke(
                    "com.apple.coredevice.feature.launchapplication",
                    Some(req_dict),
                )
                .await?;
            let pid = reply
                .as_dictionary()
                .and_then(|d| d.get("processToken"))
                .and_then(plist::Value::as_dictionary)
                .and_then(|t| t.get("processIdentifier"))
                .and_then(|v| {
                    v.as_unsigned_integer()
                        .or_else(|| v.as_signed_integer().and_then(|n| u64::try_from(n).ok()))
                })
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| ProtocolError::Service {
                    service: "com.apple.coredevice.appservice".to_owned(),
                    message: "launchapplication reply missing processToken.processIdentifier"
                        .to_owned(),
                })?;
            Ok(pid)
        })
        .await;

        let pid = match pid_res {
            Ok(pid) => pid,
            Err(ProtocolError::Timeout(message)) => {
                if self.locked_or_asleep().await {
                    return Err(ProtocolError::DeviceLocked {
                        operation: "open_url".to_owned(),
                    });
                }
                return Err(ProtocolError::Timeout(message));
            }
            Err(err) => return Err(err),
        };

        self.invalidate_ax_cache().await;
        Ok((resolved.bundle_id, pid))
    }

    /// Install or upgrade a local `.ipa` file or `.app` bundle directory onto the iPhone via
    /// AFC `/PublicStaging` + `installation_proxy` (USB or RSD shim).
    pub async fn install_app(
        &mut self,
        local_path: &Path,
        upgrade: bool,
    ) -> ProtocolResult<AppInstallSummary> {
        let (ipa_bytes, metadata, staging_name) =
            prepare_ipa_package_async(local_path.to_path_buf()).await?;
        let ipa_size_bytes = ipa_bytes.len() as u64;
        let install_timeout = self.io_timeout.max(Duration::from_secs(180));

        let staging_path = with_io_timeout(install_timeout, "install_app", async {
            let mut afc = self.open_afc_client(install_timeout).await?;
            let mut proxy = self.open_installation_proxy(install_timeout).await?;
            stage_and_install_ipa(&mut afc, &mut proxy, &ipa_bytes, &staging_name, upgrade).await
        })
        .await?;

        self.invalidate_ax_cache().await;
        Ok(AppInstallSummary {
            bundle_id: metadata.bundle_id,
            display_name: metadata.display_name,
            short_version: metadata.short_version,
            bundle_version: metadata.bundle_version,
            url_schemes: metadata.url_schemes,
            staging_path,
            ipa_size_bytes,
            upgraded: upgrade,
        })
    }

    /// Uninstall an installed application by bundle identifier via CoreDevice `AppServiceClient`
    /// with automatic fallback to `installation_proxy` (`Uninstall`).
    pub async fn uninstall_app(&mut self, bundle_id: &str) -> ProtocolResult<()> {
        let trimmed = bundle_id.trim();
        if trimmed.is_empty() {
            return Err(ProtocolError::InvalidArgument(
                "bundle_id must not be empty".to_owned(),
            ));
        }
        let timeout = self.io_timeout.max(Duration::from_secs(60));
        let appservice_res = with_io_timeout(timeout, "uninstall_app(appservice)", async {
            let mut client: AppServiceClient<Box<dyn idevice::ReadWrite + 'static>> = self
                .tunnel
                .connect_service_with_timeout(&mut self.handshake, timeout)
                .await?;
            client
                .uninstall_app(trimmed)
                .await
                .map_err(ProtocolError::Idevice)
        })
        .await;

        if let Err(primary_err) = appservice_res {
            debug!(
                "CoreDevice AppService uninstall_app failed ({primary_err}); falling back to installation_proxy"
            );
            with_io_timeout(timeout, "uninstall_app(installation_proxy)", async {
                let mut proxy = self.open_installation_proxy(timeout).await?;
                proxy.uninstall(trimmed).await
            })
            .await?;
        }

        self.invalidate_ax_cache().await;
        Ok(())
    }

    /// Read the active iOS system appearance (`"light"` or `"dark"`) via CoreDevice
    /// `ConfigurationServiceClient`.
    pub async fn get_appearance(&mut self) -> ProtocolResult<String> {
        let timeout = self.io_timeout;
        with_io_timeout(timeout, "get_appearance", async {
            let mut cfg: ConfigurationServiceClient<Box<dyn idevice::ReadWrite + 'static>> = self
                .tunnel
                .connect_service_with_timeout(&mut self.handshake, timeout)
                .await?;
            let style = cfg.get_user_interface_style().await?;
            Ok(style.as_str().to_owned())
        })
        .await
    }

    /// Switch iOS system appearance (`"light"` or `"dark"`) via CoreDevice
    /// `ConfigurationServiceClient`.
    pub async fn set_appearance(&mut self, style: &str) -> ProtocolResult<String> {
        let parsed = match style.trim().to_ascii_lowercase().as_str() {
            "light" => UserInterfaceStyle::Light,
            "dark" => UserInterfaceStyle::Dark,
            other => {
                return Err(ProtocolError::InvalidArgument(format!(
                    "invalid appearance style {other:?}; expected 'light' or 'dark'"
                )));
            }
        };
        let timeout = self.io_timeout;
        with_io_timeout(timeout, "set_appearance", async {
            let mut cfg: ConfigurationServiceClient<Box<dyn idevice::ReadWrite + 'static>> = self
                .tunnel
                .connect_service_with_timeout(&mut self.handshake, timeout)
                .await?;
            cfg.set_user_interface_style(parsed).await?;
            Ok(parsed.as_str().to_owned())
        })
        .await
    }

    /// Toggle iOS Reduce Motion accessibility setting via CoreDevice `ConfigurationServiceClient`.
    pub async fn set_reduce_motion(&mut self, enabled: bool) -> ProtocolResult<()> {
        let timeout = self.io_timeout;
        with_io_timeout(timeout, "set_reduce_motion", async {
            let mut cfg: ConfigurationServiceClient<Box<dyn idevice::ReadWrite + 'static>> = self
                .tunnel
                .connect_service_with_timeout(&mut self.handshake, timeout)
                .await?;
            set_device_reduce_motion(&mut cfg, enabled).await
        })
        .await
    }

    /// Set iOS Dynamic Type text size (e.g. `"medium"`, `"large"`, `"extraLarge"`) via CoreDevice
    /// `ConfigurationServiceClient`.
    pub async fn set_text_size(&mut self, size: &str) -> ProtocolResult<()> {
        let timeout = self.io_timeout;
        with_io_timeout(timeout, "set_text_size", async {
            let mut cfg: ConfigurationServiceClient<Box<dyn idevice::ReadWrite + 'static>> = self
                .tunnel
                .connect_service_with_timeout(&mut self.handshake, timeout)
                .await?;
            set_device_text_size(&mut cfg, size).await
        })
        .await
    }

    /// Read the active CoreDevice configuration snapshot (appearance, accessibility settings,
    /// Dynamic Type text size, Liquid Glass opacity) via `ConfigurationServiceClient`.
    pub async fn read_device_configuration(
        &mut self,
    ) -> ProtocolResult<DeviceConfigurationSnapshot> {
        let timeout = self.io_timeout;
        with_io_timeout(timeout, "read_device_configuration", async {
            let mut cfg: ConfigurationServiceClient<Box<dyn idevice::ReadWrite + 'static>> = self
                .tunnel
                .connect_service_with_timeout(&mut self.handshake, timeout)
                .await?;
            Ok(read_device_configuration(&mut cfg).await)
        })
        .await
    }

    /// Toggle iOS Reduce Transparency accessibility setting via CoreDevice `ConfigurationServiceClient`.
    pub async fn set_reduce_transparency(&mut self, enabled: bool) -> ProtocolResult<()> {
        let timeout = self.io_timeout;
        with_io_timeout(timeout, "set_reduce_transparency", async {
            let mut cfg: ConfigurationServiceClient<Box<dyn idevice::ReadWrite + 'static>> = self
                .tunnel
                .connect_service_with_timeout(&mut self.handshake, timeout)
                .await?;
            set_device_reduce_transparency(&mut cfg, enabled).await
        })
        .await
    }

    /// Toggle iOS Increase Contrast accessibility setting via CoreDevice `ConfigurationServiceClient`.
    pub async fn set_increase_contrast(&mut self, enabled: bool) -> ProtocolResult<()> {
        let timeout = self.io_timeout;
        with_io_timeout(timeout, "set_increase_contrast", async {
            let mut cfg: ConfigurationServiceClient<Box<dyn idevice::ReadWrite + 'static>> = self
                .tunnel
                .connect_service_with_timeout(&mut self.handshake, timeout)
                .await?;
            set_device_increase_contrast(&mut cfg, enabled).await
        })
        .await
    }

    /// Toggle iOS Show Borders accessibility setting via CoreDevice `ConfigurationServiceClient`.
    pub async fn set_show_borders(&mut self, enabled: bool) -> ProtocolResult<()> {
        let timeout = self.io_timeout;
        with_io_timeout(timeout, "set_show_borders", async {
            let mut cfg: ConfigurationServiceClient<Box<dyn idevice::ReadWrite + 'static>> = self
                .tunnel
                .connect_service_with_timeout(&mut self.handshake, timeout)
                .await?;
            set_device_show_borders(&mut cfg, enabled).await
        })
        .await
    }

    /// Set iOS 26+/27+ Liquid Glass opacity (`0.0..=1.0`) via CoreDevice `ConfigurationServiceClient`.
    pub async fn set_liquid_glass_opacity(&mut self, opacity: f64) -> ProtocolResult<()> {
        let timeout = self.io_timeout;
        with_io_timeout(timeout, "set_liquid_glass_opacity", async {
            let mut cfg: ConfigurationServiceClient<Box<dyn idevice::ReadWrite + 'static>> = self
                .tunnel
                .connect_service_with_timeout(&mut self.handshake, timeout)
                .await?;
            set_device_liquid_glass_opacity(&mut cfg, opacity).await
        })
        .await
    }

    /// Rotate device orientation via CoreDevice `OrientationServiceClient`.
    pub async fn rotate_device_orientation(
        &mut self,
        direction: DeviceRotationDirection,
    ) -> ProtocolResult<DeviceOrientationState> {
        let timeout = self.io_timeout;
        with_io_timeout(timeout, "rotate_device_orientation", async {
            let mut client: OrientationServiceClient<Box<dyn idevice::ReadWrite + 'static>> = self
                .tunnel
                .connect_service_with_timeout(&mut self.handshake, timeout)
                .await?;
            rotate_device_orientation(&mut client, direction).await
        })
        .await
    }

    async fn open_amfi_client(&mut self, timeout: Duration) -> ProtocolResult<AmfiClient> {
        if let Some(svc) = self.handshake.services.get(AMFI_RSD_SERVICE) {
            let port = svc.port;
            let raw_stream = self.tunnel.connect_port_with_timeout(port, timeout).await?;
            let mut idev = idevice::Idevice::new(raw_stream, CLIENT_LABEL);
            with_io_timeout(timeout, "amfi_rsd_checkin", async {
                idev.rsd_checkin().await.map_err(ProtocolError::from)
            })
            .await?;
            return Ok(AmfiClient::new(idev));
        }
        if let Some(provider) = self.usb_provider.as_ref() {
            return with_io_timeout(timeout, "amfi_usb_connect", async {
                AmfiClient::connect(provider)
                    .await
                    .map_err(ProtocolError::from)
            })
            .await;
        }
        Err(ProtocolError::Service {
            service: AMFI_SERVICE.to_owned(),
            message: "AMFI service is unavailable on this transport".to_owned(),
        })
    }

    /// Query iOS Developer Mode status via `com.apple.amfi.lockdown`.
    pub async fn amfi_developer_mode_status(&mut self) -> ProtocolResult<bool> {
        let timeout = self.io_timeout;
        let mut client = self.open_amfi_client(timeout).await?;
        with_io_timeout(timeout, "amfi_developer_mode_status", async {
            get_developer_mode_status(&mut client).await
        })
        .await
    }

    /// Reveal the Developer Mode toggle in iOS Settings via `com.apple.amfi.lockdown`.
    pub async fn amfi_reveal_developer_mode(&mut self) -> ProtocolResult<()> {
        let timeout = self.io_timeout;
        let mut client = self.open_amfi_client(timeout).await?;
        with_io_timeout(timeout, "amfi_reveal_developer_mode", async {
            reveal_developer_mode(&mut client).await
        })
        .await
    }

    async fn open_diagnostics_relay_client(
        &mut self,
        timeout: Duration,
    ) -> ProtocolResult<DiagnosticsRelayClient> {
        let rsd_shim = format!("{DIAGNOSTICS_RELAY_SERVICE}.shim.remote");
        if let Some(svc) = self.handshake.services.get(&rsd_shim) {
            let port = svc.port;
            let raw_stream = self.tunnel.connect_port_with_timeout(port, timeout).await?;
            let mut idev = idevice::Idevice::new(raw_stream, CLIENT_LABEL);
            with_io_timeout(timeout, "diagnostics_relay_rsd_checkin", async {
                idev.rsd_checkin().await.map_err(ProtocolError::from)
            })
            .await?;
            return Ok(DiagnosticsRelayClient::new(idev));
        }
        if let Some(provider) = self.usb_provider.as_ref() {
            return with_io_timeout(timeout, "diagnostics_relay_usb_connect", async {
                DiagnosticsRelayClient::connect(provider)
                    .await
                    .map_err(ProtocolError::from)
            })
            .await;
        }
        Err(ProtocolError::Service {
            service: DIAGNOSTICS_RELAY_SERVICE.to_owned(),
            message: "DiagnosticsRelay service is unavailable on this transport".to_owned(),
        })
    }

    /// Query typed battery & thermal telemetry (with iOS 27.2.1+ `AppleSmartBatteryPack` fallback).
    pub async fn battery_thermal_info(&mut self) -> ProtocolResult<BatteryThermalInfo> {
        let timeout = self.io_timeout;
        let mut client = self.open_diagnostics_relay_client(timeout).await?;
        with_io_timeout(timeout, "battery_thermal_info", async {
            get_battery_thermal_info(&mut client).await
        })
        .await
    }

    /// List available DVT Condition Inducer groups & profiles (network/thermal simulation).
    pub async fn list_condition_inducers(
        &mut self,
    ) -> ProtocolResult<Vec<ConditionInducerGroupInfo>> {
        let timeout = self.io_timeout;
        let mut remote = self.open_dvt_remote_server(timeout).await?;
        with_io_timeout(timeout, "list_condition_inducers", async {
            list_condition_inducers(&mut remote).await
        })
        .await
    }

    /// Enable a DVT Condition Inducer profile by `(condition_id, profile_id)`.
    pub async fn enable_condition_inducer(
        &mut self,
        condition_id: &str,
        profile_id: &str,
    ) -> ProtocolResult<()> {
        let timeout = self.io_timeout;
        let mut remote = self.open_dvt_remote_server(timeout).await?;
        with_io_timeout(timeout, "enable_condition_inducer", async {
            enable_condition_inducer(&mut remote, condition_id, profile_id).await
        })
        .await
    }

    /// Disable any active DVT Condition Inducer profile.
    pub async fn disable_condition_inducer(&mut self) -> ProtocolResult<()> {
        let timeout = self.io_timeout;
        let mut remote = self.open_dvt_remote_server(timeout).await?;
        with_io_timeout(timeout, "disable_condition_inducer", async {
            disable_condition_inducer(&mut remote).await
        })
        .await
    }

    /// Sample one DVT Graphics FPS / GPU frame telemetry snapshot.
    pub async fn sample_graphics_metrics(
        &mut self,
        interval_secs: f64,
    ) -> ProtocolResult<GraphicsMetrics> {
        let timeout = self.io_timeout;
        let mut remote = self.open_dvt_remote_server(timeout).await?;
        with_io_timeout(timeout, "sample_graphics_metrics", async {
            sample_graphics_metrics(&mut remote, interval_secs, timeout).await
        })
        .await
    }

    /// Sample one DVT Energy Monitor telemetry snapshot for `pids`.
    pub async fn sample_energy_metrics(
        &mut self,
        pids: &[u32],
        sample_delay: Duration,
    ) -> ProtocolResult<Vec<EnergyMetrics>> {
        let timeout = self.io_timeout;
        let mut remote = self.open_dvt_remote_server(timeout).await?;
        with_io_timeout(timeout, "sample_energy_metrics", async {
            sample_energy_metrics(&mut remote, pids, sample_delay).await
        })
        .await
    }

    /// Sample one DVT Sysmontap CPU / process / system snapshot.
    pub async fn sample_sysmon_metrics(
        &mut self,
        interval_ms: u32,
        process_attributes: Option<&[&str]>,
        system_attributes: Option<&[&str]>,
    ) -> ProtocolResult<SysmonMetrics> {
        let timeout = self.io_timeout;
        let proc_attrs = process_attributes
            .map(|attrs| attrs.iter().map(|s| (*s).to_owned()).collect())
            .unwrap_or_default();
        let sys_attrs = system_attributes
            .map(|attrs| attrs.iter().map(|s| (*s).to_owned()).collect())
            .unwrap_or_default();
        let mut remote = self.open_dvt_remote_server(timeout).await?;
        with_io_timeout(timeout, "sample_sysmon_metrics", async {
            sample_sysmon_metrics(&mut remote, interval_ms, proc_attrs, sys_attrs, timeout).await
        })
        .await
    }

    async fn ensure_location_sim_actor(&mut self) -> ProtocolResult<()> {
        if let Some(ref active) = self.location_sim {
            if !active.tx.is_closed() && !active.task.is_finished() {
                return Ok(());
            }
        }
        self.location_sim = None;

        let timeout = self.io_timeout;
        let mut remote = self.open_dvt_remote_server(timeout).await?;
        // Drain initial capabilities broadcast if sent by dtservicehub without stalling.
        let _ = tokio::time::timeout(Duration::from_secs(2), remote.read_message(0)).await;

        let (ready_tx, ready_rx) = oneshot::channel::<ProtocolResult<()>>();
        let (cmd_tx, mut cmd_rx) = mpsc::channel::<LocationSimCommand>(8);

        let task = tokio::spawn(async move {
            let mut loc = match LocationSimulationClient::new(&mut remote).await {
                Ok(client) => {
                    let _ = ready_tx.send(Ok(()));
                    client
                }
                Err(err) => {
                    let _ = ready_tx.send(Err(ProtocolError::Idevice(err)));
                    return;
                }
            };
            while let Some(cmd) = cmd_rx.recv().await {
                match cmd {
                    LocationSimCommand::Set {
                        latitude,
                        longitude,
                        reply,
                    } => {
                        let res = loc
                            .set(latitude, longitude)
                            .await
                            .map_err(ProtocolError::Idevice);
                        let _ = reply.send(res);
                    }
                    LocationSimCommand::Clear { reply } => {
                        let res = loc.clear().await.map_err(ProtocolError::Idevice);
                        let _ = reply.send(res);
                        break;
                    }
                }
            }
        });

        match tokio::time::timeout(timeout, ready_rx).await {
            Ok(Ok(Ok(()))) => {
                self.location_sim = Some(ActiveLocationSimulation { tx: cmd_tx, task });
                Ok(())
            }
            Ok(Ok(Err(err))) => {
                task.abort();
                Err(err)
            }
            Ok(Err(_)) => {
                task.abort();
                Err(ProtocolError::Connection(
                    "LocationSimulation DVT task exited during initialization".to_owned(),
                ))
            }
            Err(_) => {
                task.abort();
                Err(ProtocolError::Timeout(format!(
                    "LocationSimulation initialization timed out after {:.1}s",
                    timeout.as_secs_f64()
                )))
            }
        }
    }

    /// Pin simulated GPS coordinates `(latitude, longitude)` on the device, keeping the DVT
    /// `LocationSimulation` channel open until [`Self::clear_simulated_location`] or session drop.
    pub async fn set_simulated_location(
        &mut self,
        latitude: f64,
        longitude: f64,
    ) -> ProtocolResult<()> {
        if !latitude.is_finite() || !(-90.0..=90.0).contains(&latitude) {
            return Err(ProtocolError::InvalidArgument(format!(
                "latitude must be in [-90.0, 90.0], got {latitude}"
            )));
        }
        if !longitude.is_finite() || !(-180.0..=180.0).contains(&longitude) {
            return Err(ProtocolError::InvalidArgument(format!(
                "longitude must be in [-180.0, 180.0], got {longitude}"
            )));
        }

        self.ensure_location_sim_actor().await?;
        let timeout = self.io_timeout;
        let (reply_tx, reply_rx) = oneshot::channel();
        let tx = self.location_sim.as_ref().unwrap().tx.clone();
        if tx
            .send(LocationSimCommand::Set {
                latitude,
                longitude,
                reply: reply_tx,
            })
            .await
            .is_err()
        {
            self.location_sim = None;
            self.ensure_location_sim_actor().await?;
            let (retry_tx, retry_rx) = oneshot::channel();
            self.location_sim
                .as_ref()
                .unwrap()
                .tx
                .send(LocationSimCommand::Set {
                    latitude,
                    longitude,
                    reply: retry_tx,
                })
                .await
                .map_err(|_| {
                    ProtocolError::Connection("LocationSimulation channel closed".to_owned())
                })?;
            return with_io_timeout(timeout, "set_simulated_location", async {
                retry_rx.await.map_err(|_| {
                    ProtocolError::Connection("LocationSimulation worker dropped".to_owned())
                })?
            })
            .await;
        }

        with_io_timeout(timeout, "set_simulated_location", async {
            reply_rx.await.map_err(|_| {
                ProtocolError::Connection("LocationSimulation worker dropped".to_owned())
            })?
        })
        .await
    }

    /// Clear any active GPS location simulation and close the DVT `LocationSimulation` channel.
    pub async fn clear_simulated_location(&mut self) -> ProtocolResult<()> {
        let timeout = self.io_timeout;
        if let Some(active) = self.location_sim.take() {
            let (reply_tx, reply_rx) = oneshot::channel();
            if active
                .tx
                .send(LocationSimCommand::Clear { reply: reply_tx })
                .await
                .is_ok()
            {
                let res = with_io_timeout(timeout, "clear_simulated_location", async {
                    reply_rx.await.map_err(|_| {
                        ProtocolError::Connection("LocationSimulation worker dropped".to_owned())
                    })?
                })
                .await;
                drop(active);
                return res;
            }
            drop(active);
        }

        // Also support clearing a location pinned by an earlier process/session.
        with_io_timeout(timeout, "clear_simulated_location(oneshot)", async {
            let mut remote = self.open_dvt_remote_server(timeout).await?;
            let _ = tokio::time::timeout(Duration::from_secs(2), remote.read_message(0)).await;
            let mut loc = LocationSimulationClient::new(&mut remote).await?;
            loc.clear().await.map_err(ProtocolError::Idevice)
        })
        .await
    }

    /// List built-in location-simulation scenarios advertised by CoreDevice `LocationServiceClient`.
    pub async fn list_location_scenarios(&mut self) -> ProtocolResult<Vec<String>> {
        let timeout = self.io_timeout;
        with_io_timeout(timeout, "list_location_scenarios", async {
            let mut client: LocationServiceClient<Box<dyn idevice::ReadWrite + 'static>> = self
                .tunnel
                .connect_service_with_timeout(&mut self.handshake, timeout)
                .await?;
            let scenarios = client.available_location_scenarios().await?;
            Ok(scenarios.into_iter().map(|s| s.name).collect())
        })
        .await
    }

    /// List files in a remote directory using CoreDevice `FileServiceClient::retrieve_directory_list`
    /// with automatic fallback to `HouseArrestClient` (for `AppDataContainer`) or `AfcClient`.
    pub async fn list_files(
        &mut self,
        domain: FileDomain,
        identifier: Option<&str>,
        remote_path: &str,
    ) -> ProtocolResult<Vec<String>> {
        let clean_rel = sanitize_remote_dir_path(remote_path)?;
        let timeout = self.io_timeout;
        let ident = identifier.map(str::trim).unwrap_or("");

        // 1. Primary: CoreDevice FileServiceClient (works over Wi-Fi and USB RSD)
        let cd_res: ProtocolResult<Vec<String>> =
            with_io_timeout(timeout, "list_files(coredevice)", async {
                let mut fs: FileServiceClient<Box<dyn idevice::ReadWrite + 'static>> = self
                    .tunnel
                    .connect_service_with_timeout(&mut self.handshake, timeout)
                    .await?;
                fs.create_session(domain.to_idevice_domain(), ident).await?;
                let mut entries = fs.retrieve_directory_list(&clean_rel).await?;
                entries.retain(|e| e != "." && e != "..");
                entries.sort();
                Ok(entries)
            })
            .await;

        if let Ok(entries) = cd_res {
            return Ok(entries);
        }

        // 2. Fallback: HouseArrest for AppDataContainer when bundle identifier is provided
        let afc_path = if clean_rel.is_empty() {
            "/".to_owned()
        } else {
            format!("/{clean_rel}")
        };

        if domain == FileDomain::AppDataContainer && !ident.is_empty() {
            let ha_res: ProtocolResult<Vec<String>> =
                with_io_timeout(timeout, "list_files(house_arrest)", async {
                    let ha = self.open_house_arrest_client(timeout).await?;
                    let mut afc = match ha.vend_container(ident).await {
                        Ok(client) => client,
                        Err(_) => {
                            let ha2 = self.open_house_arrest_client(timeout).await?;
                            ha2.vend_documents(ident).await?
                        }
                    };
                    let mut entries = afc.list_dir(&afc_path).await?;
                    entries.retain(|e| e != "." && e != "..");
                    entries.sort();
                    Ok(entries)
                })
                .await;
            if let Ok(entries) = ha_res {
                return Ok(entries);
            }
        }

        // 3. Final fallback: AFC (media jail)
        with_io_timeout(timeout, "list_files(afc)", async {
            let mut afc = self.open_afc_client(timeout).await?;
            let mut entries = afc.list_dir(&afc_path).await?;
            entries.retain(|e| e != "." && e != "..");
            entries.sort();
            Ok(entries)
        })
        .await
    }

    async fn open_house_arrest_client(
        &mut self,
        timeout: Duration,
    ) -> ProtocolResult<HouseArrestClient> {
        let usb_probe_timeout = timeout.min(Duration::from_secs(5));
        if let Some(provider) = self.usb_provider.as_ref() {
            if let Ok(Ok(client)) =
                tokio::time::timeout(usb_probe_timeout, HouseArrestClient::connect(provider)).await
            {
                return Ok(client);
            }
        }
        self.tunnel
            .connect_service_with_timeout::<HouseArrestClient>(&mut self.handshake, timeout)
            .await
    }

    async fn open_crash_report_client(
        &mut self,
        timeout: Duration,
    ) -> ProtocolResult<CrashReportCopyMobileClient> {
        let usb_probe_timeout = timeout.min(Duration::from_secs(5));
        if let Some(provider) = self.usb_provider.as_ref() {
            match tokio::time::timeout(
                usb_probe_timeout,
                CrashReportCopyMobileClient::connect(provider),
            )
            .await
            {
                Ok(Ok(client)) => return Ok(client),
                Ok(Err(err)) => {
                    debug!(
                        "USB CrashReportCopyMobile connect failed ({err}); falling back to RSD shim"
                    );
                }
                Err(_) => {
                    debug!("USB CrashReportCopyMobile connect timed out; falling back to RSD shim");
                }
            }
        }
        self.tunnel
            .connect_service_with_timeout::<CrashReportCopyMobileClient>(
                &mut self.handshake,
                timeout,
            )
            .await
    }

    /// List (and optionally read & summarize) iOS crash reports universally across both Wi-Fi
    /// CoreDevice RSD (`CrashReportCopyMobileClient` shim / `FileServiceClient` `SystemCrashLogs`)
    /// and USB (`CrashReportCopyMobileClient` / `AfcClient`).
    pub async fn list_crashes_universal(
        &mut self,
        filter: &CrashFilter,
        include_summaries: bool,
    ) -> ProtocolResult<Vec<CrashReportContent>> {
        let timeout = self.io_timeout.max(Duration::from_secs(30));
        // Reserve a small buffer below the outer backend timeout so bounded per-file
        // pulls finish cleanly (returning metadata-only entries if needed) instead of
        // cancelling the entire future and evicting a healthy Wi-Fi tunnel.
        let overall_deadline =
            std::time::Instant::now() + timeout.saturating_sub(Duration::from_secs(3));

        // 1. Try CrashReportCopyMobileClient (works over both USB lockdownd and Wi-Fi RSD shim)
        if let Ok(mut client) = self
            .open_crash_report_client(timeout.min(Duration::from_secs(10)))
            .await
        {
            let mut entries = Vec::new();
            let mut dirs = vec!["/".to_owned()];
            if filter.include_retired {
                dirs.push("/Retired".to_owned());
            }
            for dir in dirs {
                let ls_budget = overall_deadline
                    .saturating_duration_since(std::time::Instant::now())
                    .min(Duration::from_secs(10));
                if ls_budget.is_zero() {
                    break;
                }
                let Ok(Ok(names)) =
                    tokio::time::timeout(ls_budget, client.ls(Some(dir.as_str()))).await
                else {
                    continue;
                };
                for name in names {
                    if name == "." || name == ".." || !is_crash_report_filename(&name) {
                        continue;
                    }
                    let rel_path = if dir == "/" {
                        name.clone()
                    } else {
                        format!("{}/{}", dir.trim_start_matches('/'), name)
                    };
                    let full_path = format!("/{rel_path}");
                    entries.push(CrashReportEntry {
                        is_ips: name.to_ascii_lowercase().contains(".ips"),
                        process_name: infer_process_name(&name),
                        name,
                        path: full_path,
                        size_bytes: None,
                        modified_at: None,
                    });
                }
            }

            let filtered = filter_crash_entries(entries, filter);
            let mut results = Vec::with_capacity(filtered.len());
            let mut stream_healthy = true;
            for mut entry in filtered {
                let remaining =
                    overall_deadline.saturating_duration_since(std::time::Instant::now());
                if include_summaries && stream_healthy && remaining >= Duration::from_millis(500) {
                    let per_file_timeout = remaining.min(Duration::from_secs(6));
                    let pull_key = entry.path.trim_start_matches('/').to_owned();
                    match tokio::time::timeout(per_file_timeout, client.pull(pull_key)).await {
                        Ok(Ok(bytes)) => {
                            let raw_text = String::from_utf8_lossy(&bytes).into_owned();
                            let summary = parse_crash_summary(&entry.name, &raw_text);
                            entry.size_bytes = Some(bytes.len() as u64);
                            entry.modified_at = summary.timestamp.clone();
                            if entry.process_name.is_none() {
                                entry.process_name = summary.app_name.clone();
                            }
                            results.push(CrashReportContent {
                                entry,
                                summary,
                                raw_text,
                            });
                            continue;
                        }
                        Ok(Err(err)) => {
                            debug!(
                                "CrashReportCopyMobile pull failed for {}: {err}",
                                entry.path
                            );
                        }
                        Err(_) => {
                            debug!("CrashReportCopyMobile pull timed out for {}", entry.path);
                            // Timed-out AFC pull may leave the underlying stream desynchronized;
                            // stop reading further bodies and return metadata-only summaries.
                            stream_healthy = false;
                        }
                    }
                }
                let summary = CrashReportSummary {
                    app_name: entry.process_name.clone(),
                    ..CrashReportSummary::default()
                };
                results.push(CrashReportContent {
                    entry,
                    summary,
                    raw_text: String::new(),
                });
            }
            return Ok(results);
        }

        // 2. Fallback: CoreDevice FileServiceClient `SystemCrashLogs`
        let fs_res: ProtocolResult<Vec<CrashReportContent>> =
            with_io_timeout(timeout, "list_crashes(fileservice)", async {
                let mut fs: FileServiceClient<Box<dyn idevice::ReadWrite + 'static>> = self
                    .tunnel
                    .connect_service_with_timeout(&mut self.handshake, timeout)
                    .await?;
                fs.create_session(FileDomain::SystemCrashLogs.to_idevice_domain(), "")
                    .await?;

                let mut entries = Vec::new();
                let mut dirs = vec!["".to_owned()];
                if filter.include_retired {
                    dirs.push("Retired".to_owned());
                }
                for dir in dirs {
                    let Ok(names) = fs.retrieve_directory_list(&dir).await else {
                        continue;
                    };
                    for name in names {
                        if name == "." || name == ".." || !is_crash_report_filename(&name) {
                            continue;
                        }
                        let rel_path = if dir.is_empty() {
                            name.clone()
                        } else {
                            format!("{dir}/{name}")
                        };
                        entries.push(CrashReportEntry {
                            is_ips: name.to_ascii_lowercase().contains(".ips"),
                            process_name: infer_process_name(&name),
                            name,
                            path: format!("/{rel_path}"),
                            size_bytes: None,
                            modified_at: None,
                        });
                    }
                }
                let filtered = filter_crash_entries(entries, filter);
                let data_port = self
                    .handshake
                    .services
                    .get("com.apple.coredevice.fileservice.data")
                    .or_else(|| {
                        self.handshake
                            .services
                            .get("com.apple.coredevice.fileservice.control")
                    })
                    .map(|s| s.port);

                let mut out = Vec::with_capacity(filtered.len());
                for mut entry in filtered {
                    if include_summaries && let Some(port) = data_port {
                        let rel = entry.path.trim_start_matches('/').to_owned();
                        let mut tunnel_clone = self.tunnel.clone();
                        if let Ok(bytes) = fs
                            .retrieve_file(&rel, || async move {
                                tunnel_clone
                                    .connect_port_with_timeout(port, timeout)
                                    .await
                                    .map_err(|e| {
                                        idevice::IdeviceError::InternalError(e.to_string())
                                    })
                            })
                            .await
                        {
                            let raw_text = String::from_utf8_lossy(&bytes).into_owned();
                            let summary = parse_crash_summary(&entry.name, &raw_text);
                            entry.size_bytes = Some(bytes.len() as u64);
                            entry.modified_at = summary.timestamp.clone();
                            out.push(CrashReportContent {
                                entry,
                                summary,
                                raw_text,
                            });
                            continue;
                        }
                    }
                    let summary = CrashReportSummary {
                        app_name: entry.process_name.clone(),
                        ..CrashReportSummary::default()
                    };
                    out.push(CrashReportContent {
                        entry,
                        summary,
                        raw_text: String::new(),
                    });
                }
                Ok(out)
            })
            .await;

        if let Ok(out) = fs_res {
            return Ok(out);
        }

        // 3. Final fallback: AFC `/CrashReports`
        with_io_timeout(timeout, "list_crashes(afc)", async {
            let mut afc = self.open_afc_client(timeout).await?;
            let entries = list_crash_reports_afc(&mut afc, None, filter).await?;
            let mut out = Vec::with_capacity(entries.len());
            for entry in entries {
                if include_summaries {
                    if let Ok(content) = read_crash_report_afc(&mut afc, &entry.path).await {
                        out.push(content);
                        continue;
                    }
                }
                let summary = CrashReportSummary {
                    app_name: entry.process_name.clone(),
                    ..CrashReportSummary::default()
                };
                out.push(CrashReportContent {
                    entry,
                    summary,
                    raw_text: String::new(),
                });
            }
            Ok(out)
        })
        .await
    }

    /// Query running processes via CoreDevice `AppServiceClient::list_processes` and map each
    /// `pid -> executable name` (e.g., `4242 -> "MobileSafari"`).
    pub async fn list_processes_pid_map(
        &mut self,
    ) -> ProtocolResult<std::collections::HashMap<u32, String>> {
        let proc_timeout = self.io_timeout.min(Duration::from_secs(6));
        let mut proc_client: AppServiceClient<Box<dyn idevice::ReadWrite + 'static>> = self
            .tunnel
            .connect_service_with_timeout(&mut self.handshake, proc_timeout)
            .await?;
        let procs = tokio::time::timeout(proc_timeout, proc_client.list_processes())
            .await
            .map_err(|_| ProtocolError::Timeout("list_processes timed out".into()))??;
        let mut map = std::collections::HashMap::with_capacity(procs.len());
        for proc_tok in procs {
            if let Some(ref url) = proc_tok.executable_url {
                let raw = url.relative.trim();
                let name = raw
                    .rsplit('/')
                    .next()
                    .filter(|s| !s.is_empty())
                    .unwrap_or(raw);
                if !name.is_empty() {
                    map.insert(proc_tok.pid, name.to_string());
                }
            }
        }
        Ok(map)
    }

    /// Capture live network packets from iOS `pcapd` (over USB or RSD), automatically falling back
    /// to DVT Instruments `NetworkMonitorClient` (`com.apple.instruments.server.services.networking`)
    /// **only** when untethered Wi-Fi CoreDevice blocks `com.apple.pcapd.shim.remote` with
    /// `ServiceProhibited` (or RSD service-unavailable).
    pub async fn capture_traffic(
        &mut self,
        duration: Duration,
        max_packets: usize,
        pcap_path: Option<&Path>,
        process_filter: Option<&str>,
    ) -> ProtocolResult<TrafficCaptureReport> {
        let connect_timeout = self.io_timeout;
        match self.open_pcapd_client(connect_timeout).await {
            Ok(mut client) => {
                capture_pcapd_traffic(
                    &mut client,
                    duration,
                    max_packets,
                    pcap_path,
                    process_filter,
                )
                .await
            }
            Err(pcap_err) if is_pcapd_service_prohibited(&pcap_err) => {
                if pcap_path.is_some() {
                    return Err(ProtocolError::Unsupported(
                        "Raw .pcap file output requires USB pcapd (iOS prohibits pcapd over Wi-Fi with ServiceProhibited); omit --output to capture live DVT network events over Wi-Fi."
                            .into(),
                    ));
                }
                debug!(
                    "pcapd prohibited ({pcap_err}); falling back to DVT NetworkMonitorClient over RSD"
                );
                let pid_names = self.list_processes_pid_map().await.unwrap_or_default();
                let mut remote = self
                    .open_dvt_remote_server(connect_timeout)
                    .await
                    .map_err(|_| pcap_err)?;
                let _ =
                    tokio::time::timeout(Duration::from_millis(800), remote.read_message(0)).await;
                crate::traffic::capture_dvt_network_traffic(
                    &mut remote,
                    duration,
                    max_packets,
                    process_filter,
                    &pid_names,
                )
                .await
            }
            Err(pcap_err) => Err(pcap_err),
        }
    }

    /// Query installed Cryptexes (including mounted DeveloperDiskImage) via `cryptexd` over RSD.
    pub async fn mounted_cryptexes(&mut self) -> ProtocolResult<Vec<(String, String)>> {
        let timeout = self.io_timeout;
        with_io_timeout(timeout, "mounted_cryptexes", async {
            match &mut self.tunnel {
                TunnelTransport::Adapter(adapter) => {
                    query_installed_cryptexes_rsd(adapter, &mut self.handshake).await
                }
                TunnelTransport::TunneldIp(ip) => {
                    query_installed_cryptexes_rsd(ip, &mut self.handshake).await
                }
            }
        })
        .await
    }

    /// Personalize and mount a Cryptex1 DeveloperDiskImage bundle from `restore_dir` over RSD
    /// (`com.apple.security.cryptexd.remote`).
    ///
    /// Validates canonical bundle confinement and size bounds for ALL manifest-referenced payloads
    /// via [`crate::ddi::validate_cryptex1_bundle_confinement`] before touching the device.
    pub async fn install_cryptex_ddi_dir(
        &mut self,
        restore_dir: &Path,
    ) -> ProtocolResult<(String, String)> {
        let validated_dir = crate::ddi::validate_cryptex1_bundle_confinement(restore_dir)?;
        let timeout = self
            .io_timeout
            .max(crate::preflight::DEFAULT_CRYPTEX_INSTALL_TIMEOUT);
        with_io_timeout(timeout, "install_cryptex_ddi_dir", async {
            match &mut self.tunnel {
                TunnelTransport::Adapter(adapter) => {
                    mount_cryptex1_bundle_rsd(adapter, &mut self.handshake, &validated_dir).await
                }
                TunnelTransport::TunneldIp(ip) => {
                    mount_cryptex1_bundle_rsd(ip, &mut self.handshake, &validated_dir).await
                }
            }
        })
        .await
    }

    /// Resolve the device's personalization identifiers (`ecid`, `board_id`, `chip_id`) across
    /// RSD handshake properties, CoreDevice `getdeviceinfo`, `ImageMounter` personalization
    /// identifiers, USB `lockdownd`, and modern `<ChipID>-<ECID>` UDIDs so PersonalizedDMG
    /// selection always pairs TSS tickets and DMG/TrustCache payloads from the exact same
    /// `BuildIdentity`.
    async fn resolve_device_personalization_ids(
        &mut self,
    ) -> ProtocolResult<DevicePersonalizationIds> {
        let mut ecid = None;
        let mut board_id = None;
        let mut chip_id = None;

        // 1. RSD handshake properties.
        merge_personalization_ids_from_lookup(
            |key| self.handshake.properties.get(key),
            &mut ecid,
            &mut board_id,
            &mut chip_id,
        );

        // 2. CoreDevice `getdeviceinfo`.
        if ecid.is_none() || board_id.is_none() || chip_id.is_none() {
            if let Ok(mut svc) = self.open_core_device_service(DEVICE_INFO_SERVICE).await {
                let probe_timeout = self.io_timeout.min(Duration::from_secs(5));
                if let Ok(p) =
                    with_io_timeout(probe_timeout, "getdeviceinfo(personalization_ids)", async {
                        svc.invoke_with_plist(
                            "com.apple.coredevice.feature.getdeviceinfo",
                            plist::Dictionary::new(),
                        )
                        .await
                        .map_err(ProtocolError::Idevice)
                    })
                    .await
                {
                    let (j_ecid, j_board, j_chip) =
                        parse_personalization_ids_from_json(&plist_to_json(&p));
                    ecid = ecid.or(j_ecid);
                    board_id = board_id.or(j_board);
                    chip_id = chip_id.or(j_chip);
                }
            }
        }

        // 3. RSD `ImageMounter::query_personalization_identifiers` (authoritative BoardId/ChipID).
        let rsd_service = ImageMounter::rsd_service_name();
        if (board_id.is_none() || chip_id.is_none())
            && self.handshake.services.contains_key(rsd_service.as_ref())
        {
            let probe_timeout = self.io_timeout.min(Duration::from_secs(5));
            let ids_res = tokio::time::timeout(probe_timeout, async {
                match &mut self.tunnel {
                    TunnelTransport::Adapter(adapter) => {
                        query_personalization_identifiers_rsd(adapter, &mut self.handshake).await
                    }
                    TunnelTransport::TunneldIp(ip) => {
                        query_personalization_identifiers_rsd(ip, &mut self.handshake).await
                    }
                }
            })
            .await;
            if let Ok(Ok(dict)) = ids_res {
                merge_personalization_ids_from_plist_dict(
                    &dict,
                    &mut ecid,
                    &mut board_id,
                    &mut chip_id,
                );
            }
        }

        // 4. USB `lockdownd` + USB `ImageMounter` fallback.
        if (ecid.is_none() || board_id.is_none() || chip_id.is_none())
            && let Some(ref provider) = self.usb_provider
        {
            let probe_timeout = self.io_timeout.min(Duration::from_secs(5));
            if let Ok(Ok(mut lc)) =
                tokio::time::timeout(probe_timeout, LockdownClient::connect(provider)).await
            {
                if ecid.is_none() {
                    if let Ok(Ok(val)) = tokio::time::timeout(
                        probe_timeout,
                        lc.get_value(Some("UniqueChipID"), None),
                    )
                    .await
                    {
                        ecid = parse_ecid_from_plist_value(&val);
                    }
                }
                if board_id.is_none() {
                    if let Ok(Ok(val)) =
                        tokio::time::timeout(probe_timeout, lc.get_value(Some("BoardId"), None))
                            .await
                    {
                        board_id = parse_ecid_from_plist_value(&val);
                    }
                }
                if chip_id.is_none() {
                    if let Ok(Ok(val)) =
                        tokio::time::timeout(probe_timeout, lc.get_value(Some("ChipID"), None))
                            .await
                    {
                        chip_id = parse_ecid_from_plist_value(&val);
                    }
                }
            }
            if board_id.is_none() || chip_id.is_none() {
                if let Ok(Ok(mut mounter)) =
                    tokio::time::timeout(probe_timeout, ImageMounter::connect(provider)).await
                {
                    if let Ok(Ok(dict)) = tokio::time::timeout(
                        probe_timeout,
                        mounter.query_personalization_identifiers(None),
                    )
                    .await
                    {
                        merge_personalization_ids_from_plist_dict(
                            &dict,
                            &mut ecid,
                            &mut board_id,
                            &mut chip_id,
                        );
                    }
                }
            }
        }

        // 5. Modern `<8-hex-ChipID>-<16-hex-ECID>` UDID fallback.
        ecid = ecid.or_else(|| parse_ecid_from_modern_udid(&self.udid));
        chip_id = chip_id.or_else(|| parse_chip_id_from_modern_udid(&self.udid));

        let ecid = ecid.ok_or_else(|| ProtocolError::Service {
            service: crate::ddi::SVC_MOBILE_IMAGE_MOUNTER.to_owned(),
            message: format!(
                "unable to resolve numeric UniqueChipID (ECID) for device '{}' via RSD properties, CoreDevice getdeviceinfo, or lockdownd",
                self.udid
            ),
        })?;

        Ok(DevicePersonalizationIds {
            ecid,
            board_id,
            chip_id,
        })
    }

    /// Personalize and mount a Personalized DeveloperDiskImage bundle (`iOS 17..=25`) from
    /// `restore_dir` over CoreDevice RSD (`com.apple.mobile.mobile_image_mounter.shim.remote`,
    /// supporting both Wi-Fi and USB tunnels via `idevice::ImageMounter::mount_personalized_rsd`),
    /// selecting the exact `(board_id, chip_id)` `BuildIdentity` and falling back to USB
    /// `lockdownd` + `mobile_image_mounter` when available (`C1.7`).
    pub async fn install_personalized_ddi_dir(&mut self, restore_dir: &Path) -> ProtocolResult<()> {
        let rsd_service = ImageMounter::rsd_service_name();
        let has_rsd_mounter = self.handshake.services.contains_key(rsd_service.as_ref());
        if !has_rsd_mounter && self.usb_provider.is_none() {
            return Err(ProtocolError::Unsupported(format!(
                "Mounting a Personalized DeveloperDiskImage (iOS 17..=25) over Wi-Fi requires RSD service '{rsd_service}', which was not advertised in the RSD handshake, and no USB connection is available."
            )));
        }

        let ids = self.resolve_device_personalization_ids().await?;
        let timeout = self
            .io_timeout
            .max(crate::preflight::DEFAULT_CRYPTEX_INSTALL_TIMEOUT);

        if has_rsd_mounter {
            let (manifest_path, image_path, trustcache_path) =
                resolve_personalized_ddi_files(restore_dir, ids.board_id, ids.chip_id)?;
            let build_manifest = read_bounded_ddi_file(
                &manifest_path,
                crate::ddi::MAX_BUILD_MANIFEST_BYTES,
                rsd_service.as_ref(),
            )
            .await?;
            let image = read_bounded_ddi_file(
                &image_path,
                crate::ddi::DEFAULT_MAX_DDI_ARTIFACT_BYTES,
                rsd_service.as_ref(),
            )
            .await?;
            let trust_cache = read_bounded_ddi_file(
                &trustcache_path,
                crate::ddi::DEFAULT_MAX_DDI_ARTIFACT_BYTES,
                rsd_service.as_ref(),
            )
            .await?;

            let rsd_res = with_io_timeout(timeout, "install_personalized_ddi_dir(rsd)", async {
                match &mut self.tunnel {
                    TunnelTransport::Adapter(adapter) => {
                        mount_personalized_ddi_rsd(
                            adapter,
                            &mut self.handshake,
                            image,
                            trust_cache,
                            &build_manifest,
                            ids.ecid,
                        )
                        .await
                    }
                    TunnelTransport::TunneldIp(ip) => {
                        mount_personalized_ddi_rsd(
                            ip,
                            &mut self.handshake,
                            image,
                            trust_cache,
                            &build_manifest,
                            ids.ecid,
                        )
                        .await
                    }
                }
            })
            .await;

            match rsd_res {
                Ok(()) => return Ok(()),
                Err(rsd_err) => {
                    // Reconcile mounted state BEFORE falling back to USB (or surfacing an error)
                    // so an already-committed mount is never double-mounted AND a reconciliation
                    // query error is never silently treated as confirmed "not mounted".
                    let reconcile_timeout = Duration::from_secs(5);
                    let reconcile = self
                        .reconcile_personalized_ddi_mounted(reconcile_timeout)
                        .await;
                    match decide_post_rsd_mount_action(reconcile, self.usb_provider.is_some()) {
                        PostRsdMountAction::AlreadyMounted => {
                            debug!(
                                "RSD PersonalizedDmg mount reported error ({rsd_err}), but post-error reconciliation confirmed Personalized DDI is already mounted"
                            );
                            return Ok(());
                        }
                        PostRsdMountAction::FallbackToUsb => {
                            if let Some(ref provider) = self.usb_provider {
                                warn!(
                                    "RSD PersonalizedDmg mount failed ({rsd_err}) and reconciliation confirmed Personalized DDI is not mounted; falling back to USB mobile_image_mounter"
                                );
                                return with_io_timeout(
                                    timeout,
                                    "install_personalized_ddi_dir(usb_fallback)",
                                    crate::ddi::mount_personalized_ddi_usb_for_device(
                                        provider,
                                        restore_dir,
                                        ids.ecid,
                                        ids.board_id,
                                        ids.chip_id,
                                    ),
                                )
                                .await;
                            }
                            return Err(rsd_err);
                        }
                        PostRsdMountAction::ReturnOriginalError => {
                            return Err(rsd_err);
                        }
                        PostRsdMountAction::FailReconciliationUnknown(reason) => {
                            return Err(ProtocolError::Service {
                                service: rsd_service.to_string(),
                                message: format!(
                                    "RSD PersonalizedDmg mount failed ({rsd_err}), and post-error mount-status reconciliation could not confirm whether the image is mounted ({reason}); refusing to double-mount over USB"
                                ),
                            });
                        }
                    }
                }
            }
        }

        let Some(ref provider) = self.usb_provider else {
            return Err(ProtocolError::Unsupported(
                "Mounting a Personalized DeveloperDiskImage (iOS 17..=25) requires RSD mobile_image_mounter.shim.remote or a USB connection."
                    .to_owned(),
            ));
        };
        with_io_timeout(
            timeout,
            "install_personalized_ddi_dir(usb)",
            crate::ddi::mount_personalized_ddi_usb_for_device(
                provider,
                restore_dir,
                ids.ecid,
                ids.board_id,
                ids.chip_id,
            ),
        )
        .await
    }

    /// Bounded 3-state check (`Mounted` / `NotMounted` / `QueryFailed`) for whether a Personalized
    /// DDI is already mounted on the device, never conflating a query failure with `NotMounted`.
    async fn reconcile_personalized_ddi_mounted(
        &mut self,
        timeout: Duration,
    ) -> PersonalizedDdiMountCheck {
        let mut query_errors: Vec<String> = Vec::new();
        let rsd_service = ImageMounter::rsd_service_name();
        if self.handshake.services.contains_key(rsd_service.as_ref()) {
            let rsd_check = tokio::time::timeout(timeout, async {
                match &mut self.tunnel {
                    TunnelTransport::Adapter(adapter) => {
                        check_personalized_ddi_mounted_rsd(adapter, &mut self.handshake).await
                    }
                    TunnelTransport::TunneldIp(ip) => {
                        check_personalized_ddi_mounted_rsd(ip, &mut self.handshake).await
                    }
                }
            })
            .await;
            match rsd_check {
                Ok(PersonalizedDdiMountCheck::Mounted) => {
                    return PersonalizedDdiMountCheck::Mounted;
                }
                Ok(PersonalizedDdiMountCheck::NotMounted) => {
                    return PersonalizedDdiMountCheck::NotMounted;
                }
                Ok(PersonalizedDdiMountCheck::QueryFailed(reason)) => {
                    query_errors.push(format!("rsd: {reason}"));
                }
                Err(_) => {
                    query_errors.push(format!(
                        "rsd: timed out after {:.1}s",
                        timeout.as_secs_f64()
                    ));
                }
            }
        }

        if let Some(ref provider) = self.usb_provider {
            match tokio::time::timeout(
                timeout,
                crate::ddi::lookup_mounted_ddi_usb(provider, "Personalized"),
            )
            .await
            {
                Ok(Ok(Some(sig))) if personalized_ddi_is_present(Some(&sig), &[]) => {
                    return PersonalizedDdiMountCheck::Mounted;
                }
                Ok(Ok(_)) => {
                    return PersonalizedDdiMountCheck::NotMounted;
                }
                Ok(Err(err)) => {
                    query_errors.push(format!("usb: {err}"));
                }
                Err(_) => {
                    query_errors.push(format!(
                        "usb: timed out after {:.1}s",
                        timeout.as_secs_f64()
                    ));
                }
            }
        }

        let summary = if query_errors.is_empty() {
            "no RSD or USB mount-status provider available".to_owned()
        } else {
            query_errors.join("; ")
        };
        PersonalizedDdiMountCheck::QueryFailed(summary)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum PersonalizedDdiMountCheck {
    Mounted,
    NotMounted,
    QueryFailed(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum PostRsdMountAction {
    AlreadyMounted,
    FallbackToUsb,
    ReturnOriginalError,
    FailReconciliationUnknown(String),
}

fn decide_post_rsd_mount_action(
    reconcile: PersonalizedDdiMountCheck,
    has_usb_provider: bool,
) -> PostRsdMountAction {
    match reconcile {
        PersonalizedDdiMountCheck::Mounted => PostRsdMountAction::AlreadyMounted,
        PersonalizedDdiMountCheck::NotMounted => {
            if has_usb_provider {
                PostRsdMountAction::FallbackToUsb
            } else {
                PostRsdMountAction::ReturnOriginalError
            }
        }
        PersonalizedDdiMountCheck::QueryFailed(reason) => {
            if has_usb_provider {
                PostRsdMountAction::FailReconciliationUnknown(reason)
            } else {
                PostRsdMountAction::ReturnOriginalError
            }
        }
    }
}

async fn read_bounded_ddi_file(
    path: &Path,
    max_bytes: u64,
    service: &str,
) -> ProtocolResult<Vec<u8>> {
    let meta = tokio::fs::metadata(path)
        .await
        .map_err(|e| ProtocolError::Service {
            service: service.to_owned(),
            message: format!("cannot stat {}: {e}", path.display()),
        })?;
    if meta.len() > max_bytes {
        return Err(ProtocolError::Service {
            service: service.to_owned(),
            message: format!(
                "DDI file {} ({} bytes) exceeds maximum allowed size of {max_bytes} bytes",
                path.display(),
                meta.len()
            ),
        });
    }
    let file = tokio::fs::File::open(path)
        .await
        .map_err(|e| ProtocolError::Service {
            service: service.to_owned(),
            message: format!("cannot open {}: {e}", path.display()),
        })?;
    let mut limited = file.take(max_bytes.saturating_add(1));
    let mut buf = Vec::with_capacity(meta.len().min(max_bytes) as usize);
    limited
        .read_to_end(&mut buf)
        .await
        .map_err(|e| ProtocolError::Service {
            service: service.to_owned(),
            message: format!("cannot read {}: {e}", path.display()),
        })?;
    if buf.len() as u64 > max_bytes {
        return Err(ProtocolError::Service {
            service: service.to_owned(),
            message: format!(
                "DDI file {} exceeded maximum allowed size of {max_bytes} bytes while reading",
                path.display()
            ),
        });
    }
    Ok(buf)
}

struct AbortOnDrop(tokio::task::JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct PendingPushProbe {
    lock_generation: u64,
    backlight_generation: u64,
    want_lock: bool,
    want_backlight: bool,
}

impl PendingPushProbe {
    fn schedule(
        &mut self,
        lock_generation: u64,
        backlight_generation: u64,
        want_lock: bool,
        want_backlight: bool,
    ) {
        if want_lock {
            self.lock_generation = lock_generation;
            self.want_lock = true;
        }
        if want_backlight {
            self.backlight_generation = backlight_generation;
            self.want_backlight = true;
        }
    }

    fn take(&mut self) -> Option<Self> {
        if !self.want_lock && !self.want_backlight {
            return None;
        }
        let out = *self;
        self.want_lock = false;
        self.want_backlight = false;
        Some(out)
    }
}

/// Cap the time spent reconnecting a stale `PasteboardPool` and retrying backup/write
/// (`min(remaining / 2, 2s)`) so a hanging reconnect cannot starve ASCII HID typing fallback
/// down to the 500ms floor.
fn pasteboard_backup_reconnect_budget(remaining: Duration) -> Duration {
    (remaining / 2).min(Duration::from_secs(2))
}

/// Returns `true` when an operation on a previously cached `PasteboardPool` failed with a
/// non-timeout stream/transport/service error that is safe to recover by dropping the stale
/// cached pool and reconnecting once (before any HID input has been dispatched).
fn should_retry_stale_pasteboard_pool(reused_cached_pool: bool, err: &ProtocolError) -> bool {
    reused_cached_pool
        && !matches!(
            err,
            ProtocolError::Timeout(_)
                | ProtocolError::AxTimeout(_)
                | ProtocolError::InvalidArgument(_)
                | ProtocolError::Unsupported(_)
                | ProtocolError::DeviceLocked { .. }
        )
}

fn evaluate_temp_pasteboard_write_decision(
    write_result: ProtocolResult<PasteboardWriteReceipt>,
    type_method: &str,
    text: &str,
) -> ProtocolResult<bool> {
    let can_fallback_hid =
        !type_method.eq_ignore_ascii_case("pasteboard") && !requires_pasteboard_typing(text);
    match write_result {
        Ok(receipt) if receipt.matched => Ok(true),
        Ok(receipt) => {
            if can_fallback_hid {
                Ok(false)
            } else {
                Err(ProtocolError::Service {
                    service: "com.apple.coredevice.pasteboardservice".to_owned(),
                    message: format!(
                        "PASTEBOARD_WRITE_VERIFY_FAILED: temporary clipboard write readback did not match after {} attempt(s); refusing to send Cmd+V",
                        receipt.attempts
                    ),
                })
            }
        }
        Err(err) => {
            if can_fallback_hid {
                Ok(false)
            } else {
                Err(err)
            }
        }
    }
}

fn should_skip_clipboard_restore(paste_ready: bool, backup: &PasteboardBackup, text: &str) -> bool {
    paste_ready && backup.is_identical_to_written_plain_text(text)
}

async fn probe_live_lock_or_backlight_on_push(
    tunnel: &mut TunnelTransport,
    device_info_port: u16,
    expected_lock_generation: u64,
    expected_backlight_generation: u64,
    want_lock: bool,
    want_backlight: bool,
    engine: &DarwinPushEngine,
) -> bool {
    let probe_timeout = Duration::from_secs(2);
    let Ok(Ok(stream)) =
        tokio::time::timeout(probe_timeout, tunnel.connect_port_inner(device_info_port)).await
    else {
        return false;
    };
    let Ok(Ok(mut svc)) =
        tokio::time::timeout(probe_timeout, CoreDeviceServiceClient::new(stream)).await
    else {
        return false;
    };

    let mut updated = false;
    if want_lock {
        if let Ok(Ok(p)) = tokio::time::timeout(
            probe_timeout,
            svc.invoke_with_plist(
                "com.apple.coredevice.feature.getlockstate",
                plist::Dictionary::new(),
            ),
        )
        .await
        {
            if let Some(is_locked) = parse_lockstate_response(&plist_to_json(&p)).locked {
                if engine
                    .record_live_lock_probe_if_current(is_locked, expected_lock_generation)
                    .await
                    .is_some()
                {
                    updated = true;
                }
            }
        }
    }

    if want_backlight || (want_lock && !updated) {
        let bl_gen = if want_backlight {
            expected_backlight_generation
        } else {
            engine.current_backlight_generation().await
        };
        if let Ok(Ok(p)) = tokio::time::timeout(
            probe_timeout,
            svc.invoke_with_plist(
                "com.apple.coredevice.feature.getdisplayinfo",
                plist::Dictionary::new(),
            ),
        )
        .await
        {
            let state = plist_to_json(&p)
                .get("backlightState")
                .and_then(|v| v.as_str())
                .map_or(DisplayAodState::Unknown, DisplayAodState::from_wire);
            if state != DisplayAodState::Unknown
                && engine
                    .update_aod_state_if_current(state, bl_gen)
                    .await
                    .is_some()
            {
                updated = true;
            }
        }
    }

    updated
}

fn personalized_ddi_is_present(lookup_sig: Option<&[u8]>, devices: &[plist::Value]) -> bool {
    if lookup_sig.is_some_and(|sig| !sig.is_empty()) {
        return true;
    }
    devices.iter().any(|entry| {
        let Some(dict) = entry.as_dictionary() else {
            return false;
        };
        let is_personalized_type = dict
            .get("ImageType")
            .or_else(|| dict.get("DiskImageType"))
            .and_then(plist::Value::as_string)
            .is_some_and(|s| s.eq_ignore_ascii_case("Personalized"));
        let is_personalized_mount = dict
            .get("MountPath")
            .and_then(plist::Value::as_string)
            .is_some_and(|p| p.trim() == "/System/Developer");
        is_personalized_type || is_personalized_mount
    })
}

async fn check_personalized_ddi_mounted_rsd<P: RsdProvider>(
    provider: &mut P,
    handshake: &mut RsdHandshake,
) -> PersonalizedDdiMountCheck {
    let mut mounter = match ImageMounter::connect_rsd(provider, handshake).await {
        Ok(m) => m,
        Err(err) => {
            return PersonalizedDdiMountCheck::QueryFailed(format!(
                "ImageMounter::connect_rsd failed: {err}"
            ));
        }
    };

    let lookup_err = match mounter.lookup_image("Personalized").await {
        Ok(sig) if personalized_ddi_is_present(Some(&sig), &[]) => {
            return PersonalizedDdiMountCheck::Mounted;
        }
        Ok(_) | Err(idevice::IdeviceError::NotFound) => None,
        Err(err) => Some(err.to_string()),
    };

    match mounter.copy_devices().await {
        Ok(devices) => {
            if personalized_ddi_is_present(None, &devices) {
                PersonalizedDdiMountCheck::Mounted
            } else {
                PersonalizedDdiMountCheck::NotMounted
            }
        }
        Err(copy_err) => match lookup_err {
            None => {
                // `lookup_image("Personalized")` authoritatively answered NotFound/empty.
                PersonalizedDdiMountCheck::NotMounted
            }
            Some(l_err) => PersonalizedDdiMountCheck::QueryFailed(format!(
                "lookup_image failed ({l_err}); copy_devices failed ({copy_err})"
            )),
        },
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DevicePersonalizationIds {
    ecid: u64,
    board_id: Option<u64>,
    chip_id: Option<u64>,
}

async fn query_personalization_identifiers_rsd<P: RsdProvider>(
    provider: &mut P,
    handshake: &mut RsdHandshake,
) -> ProtocolResult<plist::Dictionary> {
    let mut mounter = ImageMounter::connect_rsd(provider, handshake).await?;
    mounter
        .query_personalization_identifiers(None)
        .await
        .map_err(ProtocolError::Idevice)
}

async fn mount_personalized_ddi_rsd<P: RsdProvider>(
    provider: &mut P,
    handshake: &mut RsdHandshake,
    image: Vec<u8>,
    trust_cache: Vec<u8>,
    build_manifest: &[u8],
    unique_chip_id: u64,
) -> ProtocolResult<()> {
    let mut mounter = ImageMounter::connect_rsd(provider, handshake).await?;
    mounter
        .mount_personalized_rsd(
            provider,
            handshake,
            image,
            trust_cache,
            build_manifest,
            None,
            unique_chip_id,
        )
        .await?;
    Ok(())
}

fn resolve_personalized_ddi_files(
    restore_dir: &Path,
    board_id: Option<u64>,
    chip_id: Option<u64>,
) -> ProtocolResult<(PathBuf, PathBuf, PathBuf)> {
    let assets =
        crate::ddi::discover_personalized_ddi_assets_for_device(restore_dir, board_id, chip_id)?;
    let build_manifest_path = assets
        .build_manifest_path
        .ok_or_else(|| ProtocolError::Service {
            service: crate::ddi::SVC_MOBILE_IMAGE_MOUNTER.to_owned(),
            message: format!(
                "missing BuildManifest.plist in {}",
                assets.restore_dir.display()
            ),
        })?;
    Ok((
        build_manifest_path,
        assets.image_path,
        assets.trustcache_path,
    ))
}

fn parse_ecid_str(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        u64::from_str_radix(hex, 16).ok()
    } else {
        trimmed.parse::<u64>().ok()
    }
}

fn parse_ecid_from_plist_value(val: &plist::Value) -> Option<u64> {
    val.as_unsigned_integer()
        .or_else(|| val.as_signed_integer().and_then(|n| u64::try_from(n).ok()))
        .or_else(|| val.as_string().and_then(parse_ecid_str))
}

fn merge_personalization_ids_from_plist_dict(
    dict: &plist::Dictionary,
    ecid: &mut Option<u64>,
    board_id: &mut Option<u64>,
    chip_id: &mut Option<u64>,
) {
    merge_personalization_ids_from_lookup(|key| dict.get(key), ecid, board_id, chip_id);
}

fn merge_personalization_ids_from_lookup<'a>(
    get: impl Fn(&str) -> Option<&'a plist::Value>,
    ecid: &mut Option<u64>,
    board_id: &mut Option<u64>,
    chip_id: &mut Option<u64>,
) {
    if ecid.is_none() {
        for key in ["UniqueChipID", "ECID", "ApECID"] {
            if let Some(v) = get(key).and_then(parse_ecid_from_plist_value) {
                *ecid = Some(v);
                break;
            }
        }
    }
    if board_id.is_none() {
        for key in ["BoardId", "BoardID", "ApBoardID"] {
            if let Some(v) = get(key).and_then(parse_ecid_from_plist_value) {
                *board_id = Some(v);
                break;
            }
        }
    }
    if chip_id.is_none() {
        for key in ["ChipID", "ChipId", "ApChipID"] {
            if let Some(v) = get(key).and_then(parse_ecid_from_plist_value) {
                *chip_id = Some(v);
                break;
            }
        }
    }
}

fn parse_u64_from_json_candidates(candidates: &[Option<&serde_json::Value>]) -> Option<u64> {
    for candidate in candidates.iter().copied().flatten() {
        if let Some(n) = candidate
            .as_u64()
            .or_else(|| candidate.as_i64().and_then(|v| u64::try_from(v).ok()))
            .or_else(|| candidate.as_str().and_then(parse_ecid_str))
        {
            return Some(n);
        }
    }
    None
}

fn parse_personalization_ids_from_json(
    json: &serde_json::Value,
) -> (Option<u64>, Option<u64>, Option<u64>) {
    let hw = json.get("hardwareProperties");
    let ecid = parse_u64_from_json_candidates(&[
        hw.and_then(|h| h.get("ecid")),
        hw.and_then(|h| h.get("uniqueChipID")),
        json.get("ecid"),
        json.get("uniqueChipID"),
        json.get("UniqueChipID"),
    ]);
    let board_id = parse_u64_from_json_candidates(&[
        hw.and_then(|h| h.get("boardID")),
        hw.and_then(|h| h.get("boardId")),
        hw.and_then(|h| h.get("BoardId")),
        json.get("boardID"),
        json.get("boardId"),
        json.get("BoardId"),
    ]);
    let chip_id = parse_u64_from_json_candidates(&[
        hw.and_then(|h| h.get("chipID")),
        hw.and_then(|h| h.get("chipId")),
        hw.and_then(|h| h.get("ChipID")),
        json.get("chipID"),
        json.get("chipId"),
        json.get("ChipID"),
    ]);
    (ecid, board_id, chip_id)
}

fn parse_ecid_from_modern_udid(udid: &str) -> Option<u64> {
    let (chip_part, ecid_part) = udid.trim().split_once('-')?;
    if chip_part.len() == 8
        && ecid_part.len() == 16
        && chip_part.chars().all(|c| c.is_ascii_hexdigit())
        && ecid_part.chars().all(|c| c.is_ascii_hexdigit())
    {
        u64::from_str_radix(ecid_part, 16).ok()
    } else {
        None
    }
}

fn parse_chip_id_from_modern_udid(udid: &str) -> Option<u64> {
    let (chip_part, ecid_part) = udid.trim().split_once('-')?;
    if chip_part.len() == 8
        && ecid_part.len() == 16
        && chip_part.chars().all(|c| c.is_ascii_hexdigit())
        && ecid_part.chars().all(|c| c.is_ascii_hexdigit())
    {
        u64::from_str_radix(chip_part, 16).ok()
    } else {
        None
    }
}

fn sanitize_remote_dir_path(raw: &str) -> ProtocolResult<String> {
    let trimmed = raw.trim().trim_start_matches('/').trim_end_matches('/');
    if trimmed.is_empty() || trimmed == "." {
        return Ok(String::new());
    }
    if trimmed.split('/').any(|seg| seg == "..") {
        return Err(ProtocolError::InvalidArgument(format!(
            "remote_path must not contain '..': {raw:?}"
        )));
    }
    Ok(trimmed.to_owned())
}

fn sanitize_remote_path(raw: &str) -> ProtocolResult<String> {
    let trimmed = raw.trim().trim_start_matches('/');
    if trimmed.is_empty() || trimmed.split('/').any(|seg| seg == "..") {
        return Err(ProtocolError::InvalidArgument(format!(
            "remote_path must be relative and not contain '..': {raw:?}"
        )));
    }
    Ok(trimmed.to_string())
}

const COREDEVICE_DIR_MODE: u64 = 0o755;
const COREDEVICE_FILE_MODE_REGULAR: u64 = 0o644;
#[cfg(any(unix, test))]
const COREDEVICE_FILE_MODE_EXECUTABLE: u64 = 0o755;
const IOS_MOBILE_UID: u32 = 501;
const IOS_MOBILE_GID: u32 = 501;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CoreDeviceRepairAttrs {
    permissions: u64,
    owner: Option<(u32, u32)>,
}

fn coredevice_uses_mobile_ownership(domain: FileDomain) -> bool {
    matches!(
        domain,
        FileDomain::AppDataContainer | FileDomain::AppGroupDataContainer | FileDomain::Temporary
    )
}

fn coredevice_mobile_owner(domain: FileDomain) -> Option<(u32, u32)> {
    coredevice_uses_mobile_ownership(domain).then_some((IOS_MOBILE_UID, IOS_MOBILE_GID))
}

#[cfg(any(unix, test))]
fn coredevice_file_mode_from_unix_permissions(unix_mode: u32) -> u64 {
    if (unix_mode & 0o111) != 0 {
        COREDEVICE_FILE_MODE_EXECUTABLE
    } else {
        COREDEVICE_FILE_MODE_REGULAR
    }
}

#[cfg(unix)]
fn coredevice_file_mode_from_metadata(metadata: &std::fs::Metadata) -> u64 {
    use std::os::unix::fs::PermissionsExt;
    coredevice_file_mode_from_unix_permissions(metadata.permissions().mode())
}

#[cfg(not(unix))]
fn coredevice_file_mode_from_metadata(_metadata: &std::fs::Metadata) -> u64 {
    COREDEVICE_FILE_MODE_REGULAR
}

fn coredevice_parent_dir_prefixes(clean_remote: &str) -> Vec<String> {
    let mut prefixes = Vec::new();
    let Some(parent) = Path::new(clean_remote).parent() else {
        return prefixes;
    };
    let mut prefix = String::new();
    for comp in parent.components() {
        let seg = comp.as_os_str().to_string_lossy();
        if seg.is_empty() || seg == "/" || seg == "." {
            continue;
        }
        if !prefix.is_empty() {
            prefix.push('/');
        }
        prefix.push_str(&seg);
        prefixes.push(prefix.clone());
    }
    prefixes
}

fn build_coredevice_create_dir_request(path: &str, mode: u64, session_id: &str) -> xpc::Dictionary {
    let mut req = xpc::Dictionary::new();
    req.insert(
        "Cmd".into(),
        xpc::XPCObject::String("FileSystemOperation".into()),
    );
    req.insert(
        "OperationType".into(),
        xpc::XPCObject::String("CreateDirectory".into()),
    );
    req.insert("Path".into(), xpc::XPCObject::String(path.to_string()));
    req.insert("Mode".into(), xpc::XPCObject::UInt64(mode));
    req.insert(
        "SessionID".into(),
        xpc::XPCObject::String(session_id.to_string()),
    );
    req
}

fn build_coredevice_get_attributes_request(path: &str, session_id: &str) -> xpc::Dictionary {
    let mut req = xpc::Dictionary::new();
    req.insert(
        "Cmd".into(),
        xpc::XPCObject::String("FileSystemOperation".into()),
    );
    req.insert(
        "OperationType".into(),
        xpc::XPCObject::String("GetAttributes".into()),
    );
    req.insert("Path".into(), xpc::XPCObject::String(path.to_string()));
    req.insert("FollowSymlinks".into(), xpc::XPCObject::Bool(true));
    req.insert(
        "SessionID".into(),
        xpc::XPCObject::String(session_id.to_string()),
    );
    req
}

fn build_coredevice_set_attributes_request(
    path: &str,
    permissions: u64,
    owner: Option<(u32, u32)>,
    session_id: &str,
) -> xpc::Dictionary {
    let payload = match owner {
        Some((uid, gid)) => serde_json::json!({
            "permissions": permissions,
            "uid": uid,
            "gid": gid,
        }),
        None => serde_json::json!({
            "permissions": permissions,
        }),
    };
    let mut req = xpc::Dictionary::new();
    req.insert(
        "Cmd".into(),
        xpc::XPCObject::String("FileSystemOperation".into()),
    );
    req.insert(
        "OperationType".into(),
        xpc::XPCObject::String("SetAttributes".into()),
    );
    req.insert("Path".into(), xpc::XPCObject::String(path.to_string()));
    req.insert(
        "Attributes".into(),
        xpc::XPCObject::Data(payload.to_string().into_bytes()),
    );
    req.insert(
        "SessionID".into(),
        xpc::XPCObject::String(session_id.to_string()),
    );
    req
}

fn build_coredevice_open_file_request(
    path: &str,
    flags: i64,
    mode: u64,
    session_id: &str,
) -> xpc::Dictionary {
    let mut req = xpc::Dictionary::new();
    req.insert(
        "Cmd".into(),
        xpc::XPCObject::String("FileSystemOperation".into()),
    );
    req.insert(
        "OperationType".into(),
        xpc::XPCObject::String("OpenFile".into()),
    );
    req.insert("Path".into(), xpc::XPCObject::String(path.to_string()));
    req.insert("Flags".into(), xpc::XPCObject::Int64(flags));
    req.insert("Mode".into(), xpc::XPCObject::UInt64(mode));
    req.insert(
        "SessionID".into(),
        xpc::XPCObject::String(session_id.to_string()),
    );
    req
}

fn coredevice_existing_dir_repair_attrs(
    attrs_json: &[u8],
    mobile_ownership: bool,
) -> Option<CoreDeviceRepairAttrs> {
    let parsed: serde_json::Value = serde_json::from_slice(attrs_json).ok()?;
    if parsed.get("fileType").and_then(serde_json::Value::as_str) != Some("directory") {
        return None;
    }
    let mode_bits = parsed
        .get("permissions")
        .and_then(serde_json::Value::as_u64)?
        & 0o7777;
    let uid = parsed.get("uid").and_then(serde_json::Value::as_u64);
    let gid = parsed.get("gid").and_then(serde_json::Value::as_u64);

    let needs_perm_repair = (mode_bits & 0o700) != 0o700;
    let needs_owner_repair = mobile_ownership
        && (uid.is_some_and(|u| u != u64::from(IOS_MOBILE_UID))
            || gid.is_some_and(|g| g != u64::from(IOS_MOBILE_GID)));
    if !needs_perm_repair && !needs_owner_repair {
        return None;
    }

    let repaired_permissions = if mode_bits == 0 {
        COREDEVICE_DIR_MODE
    } else if needs_perm_repair {
        mode_bits | 0o700
    } else {
        mode_bits
    };
    let owner = mobile_ownership.then_some((IOS_MOBILE_UID, IOS_MOBILE_GID));
    Some(CoreDeviceRepairAttrs {
        permissions: repaired_permissions,
        owner,
    })
}

fn resolve_wifi_target_with_saved(
    config: &ConnectionConfig,
    saved: &[SavedWifiEndpoint],
    cached_port_lookup: impl Fn(&str, Option<&str>) -> Option<u16>,
) -> ProtocolResult<(String, u16)> {
    if let Some(target) = config.resolved_tailnet_target()? {
        let ip_str = target.ip.to_string();
        let explicit_port = config.wifi_port.or_else(|| {
            std::env::var(TAILNET_PORT_ENV)
                .ok()
                .and_then(|s| s.parse::<u16>().ok())
        });
        let port = explicit_port
            .or_else(|| cached_port_lookup(&ip_str, config.udid.as_deref()))
            .or_else(|| {
                saved
                    .iter()
                    .find(|e| {
                        e.ip.eq_ignore_ascii_case(&ip_str)
                            && config
                                .udid
                                .as_deref()
                                .is_none_or(|u| e.udid.eq_ignore_ascii_case(u))
                    })
                    .map(|e| e.port)
            })
            .unwrap_or(target.remote_pairing_port);
        return Ok((ip_str, port));
    }
    if let Some(host) = config
        .wifi_host
        .clone()
        .or_else(|| std::env::var("AGENT_IPHONE_WIFI_HOST").ok())
    {
        let (clean_host, inline_port) = split_wifi_host_and_port(&host);
        if !clean_host.is_empty() {
            let port = inline_port
                .or(config.wifi_port)
                .or_else(|| {
                    std::env::var("AGENT_IPHONE_WIFI_PORT")
                        .ok()
                        .and_then(|s| s.parse().ok())
                })
                .or_else(|| cached_port_lookup(&clean_host, config.udid.as_deref()))
                .or_else(|| {
                    saved
                        .iter()
                        .find(|e| {
                            e.ip.eq_ignore_ascii_case(&clean_host)
                                && config
                                    .udid
                                    .as_deref()
                                    .is_none_or(|u| e.udid.eq_ignore_ascii_case(u))
                        })
                        .map(|e| e.port)
                })
                .unwrap_or(DEFAULT_WIFI_PAIRING_PORT);
            return Ok((clean_host, port));
        }
    }
    if let Some(ep) = saved.iter().find(|e| {
        config
            .udid
            .as_deref()
            .is_none_or(|u| e.udid.eq_ignore_ascii_case(u))
    }) {
        let port = cached_port_lookup(&ep.ip, Some(&ep.udid)).unwrap_or(ep.port);
        return Ok((ep.ip.clone(), port));
    }
    Err(ProtocolError::DeviceNotFound(
        "No Wi-Fi host configured or saved".to_string(),
    ))
}

fn resolve_wifi_target(config: &ConnectionConfig) -> ProtocolResult<(String, u16)> {
    let saved = list_saved_wifi_endpoints();
    let cache = shared_endpoint_cache();
    resolve_wifi_target_with_saved(config, &saved, |ip, udid| {
        cache.find_by_ip(ip, udid).map(|e| e.port)
    })
}

/// Helper to verify a Wi-Fi IP and return its paired UDID + saved endpoint struct.
pub async fn verify_wifi_endpoint(
    ip: &str,
    port: u16,
    expected_udid: Option<&str>,
) -> ProtocolResult<SavedWifiEndpoint> {
    let (clean_ip, inline_port) = split_wifi_host_and_port(ip);
    let connect_port = inline_port.unwrap_or(port);
    let mut sess = Box::pin(ProtocolSession::connect_wifi(
        &clean_ip,
        connect_port,
        expected_udid,
    ))
    .await?;
    let effective_port = sess.connected_wifi_port().unwrap_or(connect_port);
    let info = Box::pin(sess.device_info()).await.ok();
    let udid = info
        .as_ref()
        .map(|i| i.udid.clone())
        .or_else(|| {
            if sess.udid.is_empty() {
                None
            } else {
                Some(sess.udid.clone())
            }
        })
        .or_else(|| expected_udid.map(ToString::to_string))
        .unwrap_or_default();
    if let Some(want) = expected_udid
        && !want.trim().is_empty()
        && !udid.eq_ignore_ascii_case(want.trim())
    {
        return Err(ProtocolError::InvalidArgument(format!(
            "udid_mismatch: expected '{want}', verified device reported '{udid}'"
        )));
    }
    if !udid.is_empty()
        && let Ok(ep) = ScopedEndpoint::parse(&clean_ip, effective_port)
    {
        let _ = shared_endpoint_cache().save_verified(&udid, &udid, ep);
    }
    Ok(SavedWifiEndpoint {
        udid,
        ip: clean_ip,
        port: effective_port,
        name: info.and_then(|i| i.device_name),
        updated_at: Some(chrono::Utc::now().to_rfc3339()),
    })
}

#[allow(clippy::type_complexity)]
fn parse_display_info_fields(
    display_info: &serde_json::Value,
) -> (
    Option<u32>,
    Option<u32>,
    Option<u32>,
    Option<u32>,
    Option<f64>,
    Orientation,
) {
    let Some(displays) = display_info.get("displays").and_then(|v| v.as_array()) else {
        return (None, None, None, None, None, Orientation::Portrait);
    };
    if displays.is_empty() {
        return (None, None, None, None, None, Orientation::Portrait);
    }
    let primary = displays
        .iter()
        .find(|d| d.get("primary").and_then(|v| v.as_bool()) == Some(true))
        .or_else(|| {
            displays
                .iter()
                .find(|d| d.get("active").and_then(|v| v.as_bool()) == Some(true))
        })
        .unwrap_or(&displays[0]);

    let current_mode = primary.get("currentMode");
    let size = current_mode
        .and_then(|m| m.get("size"))
        .or_else(|| primary.get("nativeSize"));

    let dims = if let Some(arr) = size.and_then(|v| v.as_array()) {
        if arr.len() >= 2 {
            arr[0].as_f64().zip(arr[1].as_f64())
        } else {
            None
        }
    } else if let Some(obj) = size.and_then(|v| v.as_object()) {
        obj.get("width")
            .and_then(|v| v.as_f64())
            .zip(obj.get("height").and_then(|v| v.as_f64()))
    } else {
        primary
            .get("width")
            .and_then(|v| v.as_f64())
            .zip(primary.get("height").and_then(|v| v.as_f64()))
    };

    let Some((w, h)) = dims else {
        return (None, None, None, None, None, Orientation::Portrait);
    };

    let raw_scale = current_mode
        .and_then(|m| m.get("scale"))
        .and_then(|v| v.as_f64())
        .or_else(|| primary.get("scale").and_then(|v| v.as_f64()))
        .or_else(|| primary.get("scaleFactor").and_then(|v| v.as_f64()))
        .or_else(|| primary.get("pointScale").and_then(|v| v.as_f64()));

    let scale = match raw_scale {
        Some(s) if s.is_finite() && s > 0.0 => s,
        _ => {
            if w.min(h) >= 1000.0 {
                3.0
            } else {
                2.0
            }
        }
    };

    let orientation = display_info
        .get("orientation")
        .and_then(|o| o.get("currentDeviceOrientation"))
        .and_then(|v| v.as_str())
        .or_else(|| primary.get("currentOrientation").and_then(|v| v.as_str()))
        .map(Orientation::from_wire)
        .unwrap_or_else(|| {
            if w > h {
                Orientation::LandscapeLeft
            } else {
                Orientation::Portrait
            }
        });

    let is_landscape = matches!(
        orientation,
        Orientation::LandscapeLeft | Orientation::LandscapeRight
    );
    let (eff_w, eff_h) = if (is_landscape && w < h) || (!is_landscape && w > h) {
        (h, w)
    } else {
        (w, h)
    };
    let pw = (eff_w / scale).round().max(1.0) as u32;
    let ph = (eff_h / scale).round().max(1.0) as u32;
    (
        Some(eff_w.round() as u32),
        Some(eff_h.round() as u32),
        Some(pw),
        Some(ph),
        Some(scale),
        orientation,
    )
}

/// Establish a RemotePairing trust record over USB (`com.apple.dt.remotepairingdeviced.lockdown`)
/// and save `remote_<UDID>.plist` into [`crate::pairing::primary_pairing_dir`].
pub async fn pair_remote_over_usb(udid_filter: Option<&str>) -> ProtocolResult<(String, PathBuf)> {
    let usb_timeout = Duration::from_secs(10);
    let (udid, svc) = with_io_timeout(usb_timeout, "pair_remote_over_usb(connect)", async {
        let mut mux = crate::muxd::connection()
            .await
            .map_err(|e| ProtocolError::Connection(format!("usbmuxd unavailable: {e}")))?;
        let devs = mux.get_devices().await?;
        let target = devs
            .into_iter()
            .filter(|d| matches!(d.connection_type, UsbmuxConnection::Usb))
            .find(|d| udid_filter.is_none_or(|u| d.udid.eq_ignore_ascii_case(u)))
            .ok_or_else(|| {
                ProtocolError::DeviceNotFound(match udid_filter {
                    Some(u) => format!("USB device {u} not found for RemotePairing"),
                    None => {
                        "No USB iOS device connected for RemotePairing. Plug the iPhone in over USB and retry."
                            .to_string()
                    }
                })
            })?;

        let udid = target.udid.clone();
        let provider = target.to_provider(crate::muxd::addr().await, CLIENT_LABEL);
        let svc = RemotePairingLockdownService::connect(&provider)
            .await
            .map_err(|e| {
                ProtocolError::Pairing(format!(
                    "Failed to open com.apple.dt.remotepairingdeviced.lockdown over USB for {udid}: {e}"
                ))
            })?;
        Ok((udid, svc))
    })
    .await?;
    let host_name = system_hostname_for_pairing();
    let mut client = svc
        .into_client(&host_name)
        .map_err(|e| ProtocolError::Pairing(format!("RemotePairing client init failed: {e}")))?;

    let existing_path = remote_pairing_file_path(&udid);
    if existing_path.exists()
        && let Ok(mut existing_rp) = load_rp_pairing_file_async(existing_path.clone()).await
    {
        // Guard against clobbering a valid saved RpPairingFile on transient USB/network glitches:
        // verify the existing pairing first and only replace it on explicit PairVerifyFailed.
        match tokio::time::timeout(
            Duration::from_secs(15),
            client.connect(&mut existing_rp, || async { "000000".to_string() }),
        )
        .await
        {
            Ok(Ok(())) => {
                let saved_path = save_rp_pairing_file_async(udid.clone(), existing_rp).await?;
                return Ok((udid, saved_path));
            }
            Ok(Err(err)) if is_pair_verify_failed_error(&err.to_string()) => {
                warn!(
                    udid = %udid,
                    "existing RemotePairing record rejected by device ({err}); re-pairing fresh credentials"
                );
            }
            Ok(Err(err)) => {
                return Err(ProtocolError::Pairing(format!(
                    "USB RemotePairing verification failed without explicit PairVerifyFailed (preserving existing {}): {err}",
                    existing_path.display()
                )));
            }
            Err(_) => {
                return Err(ProtocolError::Pairing(format!(
                    "Timed out verifying existing RemotePairing record (preserving existing {})",
                    existing_path.display()
                )));
            }
        }
    }

    let mut rp_file = RpPairingFile::generate(&host_name);
    tokio::time::timeout(
        Duration::from_secs(60),
        client.connect(&mut rp_file, || async { "000000".to_string() }),
    )
    .await
    .map_err(|_| {
        ProtocolError::Pairing(
            "Timed out after 60s waiting for RemotePairing consent on the iPhone. Unlock the iPhone and tap Trust."
                .to_string(),
        )
    })?
    .map_err(|e| ProtocolError::Pairing(format!("USB RemotePairing handshake failed: {e}")))?;

    let saved_path = save_rp_pairing_file_async(udid.clone(), rp_file).await?;
    Ok((udid, saved_path))
}

/// Convenience shared-session wrapper for async services.
pub type SharedProtocolSession = Arc<Mutex<Option<ProtocolSession>>>;

#[cfg(test)]
mod tests {

    #[test]
    fn unlock_wait_budget_parsing_is_strict() {
        assert_eq!(parse_wait_unlock_budget(None), Duration::ZERO);
        assert_eq!(parse_wait_unlock_budget(Some("")), Duration::ZERO);
        assert_eq!(parse_wait_unlock_budget(Some("0")), Duration::ZERO);
        assert_eq!(parse_wait_unlock_budget(Some("-5")), Duration::ZERO);
        assert_eq!(parse_wait_unlock_budget(Some("nope")), Duration::ZERO);
        assert_eq!(parse_wait_unlock_budget(Some("nan")), Duration::ZERO);
        assert_eq!(
            parse_wait_unlock_budget(Some(" 30 ")),
            Duration::from_secs(30)
        );
        assert_eq!(
            parse_wait_unlock_budget(Some("0.5")),
            Duration::from_millis(500)
        );
    }
    use super::*;

    #[test]
    fn effective_transport_mode_prefers_wifi_when_wifi_host_explicit() {
        let auto_default = ConnectionConfig::default();
        assert_eq!(effective_transport_mode(&auto_default), "auto");

        let explicit_wifi_host = ConnectionConfig {
            wifi_host: Some("192.168.0.14".into()),
            wifi_port: Some(49152),
            ..Default::default()
        };
        assert_eq!(effective_transport_mode(&explicit_wifi_host), "wifi");

        let auto_with_wifi_host = ConnectionConfig {
            transport: Some("auto".into()),
            wifi_host: Some("192.168.0.14".into()),
            ..Default::default()
        };
        assert_eq!(effective_transport_mode(&auto_with_wifi_host), "wifi");

        let explicit_usb_overrides = ConnectionConfig {
            transport: Some("usb".into()),
            wifi_host: Some("192.168.0.14".into()),
            ..Default::default()
        };
        assert_eq!(effective_transport_mode(&explicit_usb_overrides), "usb");

        let blank_wifi_host = ConnectionConfig {
            wifi_host: Some("   ".into()),
            ..Default::default()
        };
        assert_eq!(effective_transport_mode(&blank_wifi_host), "auto");
    }

    #[test]
    fn split_wifi_host_and_port_handles_ipv4_ipv6_and_inline_ports() {
        assert_eq!(
            split_wifi_host_and_port("100.80.140.22:51234"),
            ("100.80.140.22".to_owned(), Some(51234))
        );
        assert_eq!(
            split_wifi_host_and_port("100.80.140.22"),
            ("100.80.140.22".to_owned(), None)
        );
        assert_eq!(
            split_wifi_host_and_port("[fe80::1%5]:54321"),
            ("fe80::1%5".to_owned(), Some(54321))
        );
        assert_eq!(split_wifi_host_and_port("[::1]"), ("::1".to_owned(), None));
        assert_eq!(
            split_wifi_host_and_port("fd7a:115c:a1e0::42"),
            ("fd7a:115c:a1e0::42".to_owned(), None)
        );
    }

    #[test]
    fn resolve_wifi_target_prefers_inline_port_then_cache_then_saved_endpoint() {
        let saved = vec![SavedWifiEndpoint {
            udid: "UDID-1".into(),
            ip: "100.80.140.22".into(),
            port: 52001,
            name: None,
            updated_at: None,
        }];

        // Inline ip:port takes precedence over everything.
        let inline_cfg = ConnectionConfig {
            wifi_host: Some("100.80.140.22:55555".into()),
            ..Default::default()
        };
        let (ip, port) =
            resolve_wifi_target_with_saved(&inline_cfg, &saved, |_, _| Some(53000)).unwrap();
        assert_eq!(ip, "100.80.140.22");
        assert_eq!(port, 55555);

        // Bare wifi_host consults saved endpoints when cache is empty.
        let bare_cfg = ConnectionConfig {
            wifi_host: Some("100.80.140.22".into()),
            ..Default::default()
        };
        let (ip, port) = resolve_wifi_target_with_saved(&bare_cfg, &saved, |_, _| None).unwrap();
        assert_eq!(ip, "100.80.140.22");
        assert_eq!(port, 52001);

        // Cache overrides saved port when present.
        let (ip, port) =
            resolve_wifi_target_with_saved(&bare_cfg, &saved, |_, _| Some(53000)).unwrap();
        assert_eq!(ip, "100.80.140.22");
        assert_eq!(port, 53000);
    }

    #[test]
    fn deterministic_rsd_host_uuid_is_stable_per_seed() {
        let u1 = deterministic_rsd_host_uuid("wifi:00008130-0011223344556677");
        let u2 = deterministic_rsd_host_uuid("WIFI:00008130-0011223344556677");
        let u3 = deterministic_rsd_host_uuid("usb:00008130-0011223344556677");
        assert_eq!(u1, u2);
        assert_ne!(u1, u3);
        assert_eq!(u1.get_version_num(), 3);
    }

    #[test]
    fn connection_refused_detection_matches_standard_os_errors() {
        let err = ProtocolError::Connection(
            "TCP connect to 100.80.140.22:49152 failed: Connection refused (os error 111)".into(),
        );
        assert!(is_connection_refused_error(&err));
        assert!(is_connection_refused_or_timed_out_message(
            "TCP connect failed: timed out",
            false
        ));
        assert!(!is_connection_refused_message("pair verify failed"));
    }

    #[test]
    fn connection_config_effective_timeout_applies_default_and_bounds() {
        assert_eq!(
            ConnectionConfig::default().effective_timeout(),
            Duration::from_secs(DEFAULT_IO_TIMEOUT_SECS)
        );
        let zero = ConnectionConfig {
            timeout_secs: Some(0),
            ..Default::default()
        };
        assert_eq!(zero.effective_timeout(), Duration::from_secs(1));
        let custom = ConnectionConfig {
            timeout_secs: Some(45),
            ..Default::default()
        };
        assert_eq!(custom.effective_timeout(), Duration::from_secs(45));
        let huge = ConnectionConfig {
            timeout_secs: Some(9999),
            ..Default::default()
        };
        assert_eq!(huge.effective_timeout(), Duration::from_secs(300));
    }

    #[tokio::test]
    async fn collect_stream_with_timeouts_handles_normal_idle_stall_overall_and_error() {
        use futures::{StreamExt, stream};

        // Normal completion
        let ok_stream = stream::iter(vec![Ok::<_, &str>(1), Ok(2), Ok(3)]);
        let res = collect_stream_with_timeouts(
            ok_stream,
            Duration::from_millis(100),
            Duration::from_millis(500),
            "test_ok",
        )
        .await
        .unwrap();
        match res {
            StreamCollectOutcome::Complete(v) => assert_eq!(v, vec![1, 2, 3]),
            StreamCollectOutcome::StreamError(e) => panic!("unexpected error: {e}"),
        }

        // Non-timeout stream error triggers fallback path
        let err_stream = stream::iter(vec![Ok(1), Err("unsupported stream")]);
        let res = collect_stream_with_timeouts(
            err_stream,
            Duration::from_millis(100),
            Duration::from_millis(500),
            "test_err",
        )
        .await
        .unwrap();
        assert!(matches!(res, StreamCollectOutcome::StreamError(_)));

        // Per-item idle stall returns Timeout promptly
        let stalled = stream::once(async { Ok::<i32, &str>(1) }).chain(stream::pending());
        let err = collect_stream_with_timeouts(
            stalled,
            Duration::from_millis(60),
            Duration::from_secs(5),
            "test_idle_stall",
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, ProtocolError::Timeout(_)),
            "expected Timeout, got {err:?}"
        );

        // Overall deadline triggers even when items keep trickling in below item_timeout
        let trickle = stream::unfold(0u32, |n| async move {
            tokio::time::sleep(Duration::from_millis(35)).await;
            Some((Ok::<u32, &str>(n), n + 1))
        });
        let err = collect_stream_with_timeouts(
            trickle,
            Duration::from_millis(200),
            Duration::from_millis(110),
            "test_overall_timeout",
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, ProtocolError::Timeout(_)),
            "expected Timeout, got {err:?}"
        );
    }

    #[test]
    fn connect_future_stays_small_for_default_tokio_worker_stacks() {
        let cfg = ConnectionConfig::default();
        let fut = ProtocolSession::connect(&cfg);
        let size = std::mem::size_of_val(&fut);
        assert!(
            size <= 16 * 1024,
            "ProtocolSession::connect future too large for 2 MiB worker stacks: {size} bytes"
        );
    }

    #[test]
    fn resolves_ecid_from_plist_json_and_modern_udid() {
        assert_eq!(
            parse_ecid_from_plist_value(&plist::Value::Integer(0x001A_2B3C_4D5E_6F00u64.into())),
            Some(0x001A_2B3C_4D5E_6F00)
        );
        assert_eq!(
            parse_ecid_from_plist_value(&plist::Value::String("0x1a2b3c4d".into())),
            Some(0x1a2b_3c4d)
        );
        assert_eq!(
            parse_personalization_ids_from_json(&serde_json::json!({
                "hardwareProperties": {
                    "ecid": 123456789u64,
                    "boardID": 6u64,
                    "chipID": "0x8140"
                }
            })),
            (Some(123_456_789), Some(6), Some(0x8140))
        );
        assert_eq!(
            parse_ecid_from_modern_udid("00008140-001A2B3C4D5E6F00"),
            Some(0x001A_2B3C_4D5E_6F00)
        );
        assert_eq!(
            parse_chip_id_from_modern_udid("00008140-001A2B3C4D5E6F00"),
            Some(0x8140)
        );
        // Legacy 40-char SHA-1 UDID must NOT be misparsed as ECID or ChipID.
        assert_eq!(
            parse_ecid_from_modern_udid("0123456789abcdef0123456789abcdef01234567"),
            None
        );
        assert_eq!(
            parse_chip_id_from_modern_udid("0123456789abcdef0123456789abcdef01234567"),
            None
        );
    }

    #[test]
    fn resolves_personalized_ddi_files_for_flat_and_xcode_manifest_mapped_layouts() {
        let make_manifest = |dmg_rel: &str, tc_rel: &str| {
            format!(
                r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>BuildIdentities</key>
  <array>
    <dict>
      <key>Manifest</key>
      <dict>
        <key>PersonalizedDMG</key>
        <dict><key>Info</key><dict><key>Path</key><string>{dmg_rel}</string></dict></dict>
        <key>LoadableTrustCache</key>
        <dict><key>Info</key><dict><key>Path</key><string>{tc_rel}</string></dict></dict>
      </dict>
    </dict>
  </array>
</dict>
</plist>"#
            )
        };

        // 1. Flat layout (`Image.dmg` + `Image.dmg.trustcache`).
        let flat = tempfile::tempdir().unwrap();
        std::fs::write(
            flat.path().join("BuildManifest.plist"),
            make_manifest("Image.dmg", "Image.dmg.trustcache"),
        )
        .unwrap();
        std::fs::write(flat.path().join("Image.dmg"), b"dmg").unwrap();
        std::fs::write(flat.path().join("Image.dmg.trustcache"), b"tc").unwrap();
        let (bm, img, tc) = resolve_personalized_ddi_files(flat.path(), None, None).unwrap();
        assert_eq!(bm, flat.path().join("BuildManifest.plist"));
        assert_eq!(img, flat.path().join("Image.dmg"));
        assert_eq!(tc, flat.path().join("Image.dmg.trustcache"));

        // 2. Xcode Restore/ multi-identity layout selects the exact `(board_id, chip_id)` BuildIdentity.
        let xcode = tempfile::tempdir().unwrap();
        let restore_dir = xcode.path().join("Restore");
        let fw = restore_dir.join("Firmware");
        std::fs::create_dir_all(&fw).unwrap();
        let multi_identity_manifest = r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>BuildIdentities</key>
  <array>
    <dict>
      <key>ApBoardID</key><string>0x04</string>
      <key>ApChipID</key><string>0x8120</string>
      <key>Manifest</key>
      <dict>
        <key>PersonalizedDMG</key>
        <dict><key>Info</key><dict><key>Path</key><string>011-11111-001.dmg</string></dict></dict>
        <key>LoadableTrustCache</key>
        <dict><key>Info</key><dict><key>Path</key><string>Firmware/011-11111-001.dmg.trustcache</string></dict></dict>
      </dict>
    </dict>
    <dict>
      <key>ApBoardID</key><string>0x06</string>
      <key>ApChipID</key><string>0x8140</string>
      <key>Manifest</key>
      <dict>
        <key>PersonalizedDMG</key>
        <dict><key>Info</key><dict><key>Path</key><string>022-22070-072.dmg</string></dict></dict>
        <key>LoadableTrustCache</key>
        <dict><key>Info</key><dict><key>Path</key><string>Firmware/022-22070-072.dmg.trustcache</string></dict></dict>
      </dict>
    </dict>
  </array>
</dict>
</plist>"#;
        std::fs::write(
            restore_dir.join("BuildManifest.plist"),
            multi_identity_manifest,
        )
        .unwrap();
        std::fs::write(restore_dir.join("011-11111-001.dmg"), b"a16-dmg").unwrap();
        std::fs::write(fw.join("011-11111-001.dmg.trustcache"), b"a16-tc").unwrap();
        std::fs::write(restore_dir.join("022-22070-072.dmg"), b"a18-dmg").unwrap();
        std::fs::write(fw.join("022-22070-072.dmg.trustcache"), b"a18-tc").unwrap();
        let (bm2, img2, tc2) =
            resolve_personalized_ddi_files(xcode.path(), Some(0x06), Some(0x8140)).unwrap();
        assert_eq!(bm2, restore_dir.join("BuildManifest.plist"));
        assert_eq!(img2, restore_dir.join("022-22070-072.dmg"));
        assert_eq!(tc2, fw.join("022-22070-072.dmg.trustcache"));

        // 3. Missing BuildManifest.plist fails closed.
        let no_manifest = tempfile::tempdir().unwrap();
        std::fs::write(no_manifest.path().join("Image.dmg"), b"dmg").unwrap();
        std::fs::write(no_manifest.path().join("Image.dmg.trustcache"), b"tc").unwrap();
        assert!(resolve_personalized_ddi_files(no_manifest.path(), None, None).is_err());

        let empty = tempfile::tempdir().unwrap();
        assert!(resolve_personalized_ddi_files(empty.path(), None, None).is_err());
    }

    #[test]
    fn connection_config_resolves_dynamic_tailnet_ports() {
        let embedded = ConnectionConfig {
            tailnet_ip: Some("100.88.12.34:54321".into()),
            ..Default::default()
        };
        let target = embedded.resolved_tailnet_target().unwrap().unwrap();
        assert_eq!(target.remote_pairing_port, 54321);
        assert_eq!(
            target.remote_pairing_port_source,
            RemotePairingPortSource::Explicit
        );

        let overridden = ConnectionConfig {
            tailnet_ip: Some("100.88.12.34:54321".into()),
            wifi_port: Some(59999),
            ..Default::default()
        };
        let target2 = overridden.resolved_tailnet_target().unwrap().unwrap();
        assert_eq!(target2.remote_pairing_port, 59999);
        assert_eq!(
            target2.remote_pairing_port_source,
            RemotePairingPortSource::Explicit
        );

        // Empty or whitespace-only AGENT_IPHONE_TAILNET_PORT must NOT shadow AGENT_IPHONE_WIFI_PORT.
        assert_eq!(parse_tailnet_env_port(Some(""), Some("55123")), Some(55123));
        assert_eq!(
            parse_tailnet_env_port(Some("   \t "), Some(" 55124 ")),
            Some(55124)
        );
        assert_eq!(
            parse_tailnet_env_port(Some("54321"), Some("55123")),
            Some(54321)
        );
        assert_eq!(parse_tailnet_env_port(None, Some("55125")), Some(55125));
        assert_eq!(parse_tailnet_env_port(Some(""), Some("   ")), None);
        assert_eq!(parse_tailnet_env_port(None, None), None);
    }

    #[test]
    fn temp_pasteboard_write_requires_matched_readback_and_skip_restore_checks_full_items() {
        let matched_receipt = PasteboardWriteReceipt {
            expected: "hello".into(),
            observed: Some("hello".into()),
            normalized_observed: Some("hello".into()),
            matched: true,
            trimmed_smart_insert: false,
            attempts: 1,
            write_seq: 1,
            read_seq: 1,
        };
        let mismatched_receipt = PasteboardWriteReceipt {
            expected: "hello".into(),
            observed: Some("stale".into()),
            normalized_observed: Some("stale".into()),
            matched: false,
            trimmed_smart_insert: false,
            attempts: 3,
            write_seq: 1,
            read_seq: 3,
        };

        // Verified write -> paste_ready = true.
        assert!(
            evaluate_temp_pasteboard_write_decision(Ok(matched_receipt), "auto", "hello").unwrap()
        );

        // Mismatched readback in auto mode with ASCII -> fall back to HID (paste_ready = false), never Cmd+V!
        assert!(
            !evaluate_temp_pasteboard_write_decision(
                Ok(mismatched_receipt.clone()),
                "auto",
                "hello"
            )
            .unwrap()
        );

        // Mismatched readback in explicit pasteboard mode or non-ASCII -> fail closed!
        let err_explicit = evaluate_temp_pasteboard_write_decision(
            Ok(mismatched_receipt.clone()),
            "pasteboard",
            "hello",
        )
        .unwrap_err();
        assert!(
            err_explicit
                .to_string()
                .contains("PASTEBOARD_WRITE_VERIFY_FAILED")
        );

        let err_unicode =
            evaluate_temp_pasteboard_write_decision(Ok(mismatched_receipt), "auto", "안녕하세요")
                .unwrap_err();
        assert!(
            err_unicode
                .to_string()
                .contains("PASTEBOARD_WRITE_VERIFY_FAILED")
        );

        // Skip-restore requires BOTH verified paste_ready AND exact multi-item plain-text identity.
        let exact_backup = PasteboardBackup {
            change_count: Some(1),
            text: Some("hello".into()),
            items: vec![PasteboardWriteItem::from_text("hello")],
            had_non_restorable_promised_items: false,
            truncated_by_size_limit: false,
            total_bytes: 15,
        };
        assert!(should_skip_clipboard_restore(true, &exact_backup, "hello"));
        assert!(
            !should_skip_clipboard_restore(false, &exact_backup, "hello"),
            "must NOT skip restore if temporary paste write was not verified"
        );
        let mut rich_backup = exact_backup.clone();
        rich_backup.items[0].types.push("public.html".into());
        rich_backup.items[0]
            .data
            .push(("public.html".into(), b"<b>hello</b>".to_vec()));
        assert!(!should_skip_clipboard_restore(true, &rich_backup, "hello"));
    }

    #[test]
    fn reconciles_personalized_ddi_mounted_state_and_coalesces_push_probes() {
        assert!(!personalized_ddi_is_present(None, &[]));
        assert!(!personalized_ddi_is_present(Some(&[]), &[]));
        assert!(personalized_ddi_is_present(Some(&[0xAA, 0xBB]), &[]));

        let mut d = plist::Dictionary::new();
        d.insert(
            "MountPath".into(),
            plist::Value::String("/System/Developer".into()),
        );
        assert!(personalized_ddi_is_present(
            None,
            &[plist::Value::Dictionary(d)]
        ));

        let mut dev = plist::Dictionary::new();
        dev.insert(
            "MountPath".into(),
            plist::Value::String("/Developer".into()),
        );
        dev.insert("ImageType".into(), plist::Value::String("Developer".into()));
        assert!(!personalized_ddi_is_present(
            None,
            &[plist::Value::Dictionary(dev)]
        ));

        // Coalescing probe preserves per-signal generations independently so a blanking event
        // never clobbers the lock generation (and vice versa).
        let mut pending = PendingPushProbe::default();
        assert!(pending.take().is_none());
        pending.schedule(3, 1, true, false);
        pending.schedule(3, 2, false, true);
        let taken = pending.take().unwrap();
        assert_eq!(taken.lock_generation, 3);
        assert_eq!(taken.backlight_generation, 2);
        assert!(taken.want_lock);
        assert!(taken.want_backlight);
        assert!(pending.take().is_none());

        // 3-state RSD mount reconciliation distinguishes Mounted, NotMounted, and QueryFailed.
        assert_eq!(
            decide_post_rsd_mount_action(PersonalizedDdiMountCheck::Mounted, true),
            PostRsdMountAction::AlreadyMounted
        );
        assert_eq!(
            decide_post_rsd_mount_action(PersonalizedDdiMountCheck::NotMounted, true),
            PostRsdMountAction::FallbackToUsb
        );
        assert_eq!(
            decide_post_rsd_mount_action(PersonalizedDdiMountCheck::NotMounted, false),
            PostRsdMountAction::ReturnOriginalError
        );
        assert_eq!(
            decide_post_rsd_mount_action(
                PersonalizedDdiMountCheck::QueryFailed("timeout".into()),
                true
            ),
            PostRsdMountAction::FailReconciliationUnknown("timeout".into())
        );
        assert_eq!(
            decide_post_rsd_mount_action(
                PersonalizedDdiMountCheck::QueryFailed("timeout".into()),
                false
            ),
            PostRsdMountAction::ReturnOriginalError
        );
    }

    #[tokio::test]
    async fn read_bounded_ddi_file_enforces_size_limit() {
        let dir = tempfile::tempdir().unwrap();
        let small = dir.path().join("small.bin");
        std::fs::write(&small, b"12345").unwrap();
        let bytes = read_bounded_ddi_file(&small, 5, "test").await.unwrap();
        assert_eq!(bytes, b"12345");

        let oversized = dir.path().join("big.bin");
        std::fs::write(&oversized, b"123456").unwrap();
        let err = read_bounded_ddi_file(&oversized, 5, "test")
            .await
            .unwrap_err();
        assert!(err.to_string().contains("exceeds maximum allowed size"));
    }

    #[test]
    fn detects_coredevice_error_10004_and_extracts_code() {
        let real_ios_27_detail = r#"Dictionary({"NSLocalizedDescription": String("The process identifier of the launched application could not be determined. It may have already terminated."), "code": Integer(10004), "domain": String("com.apple.dt.CoreDeviceError")})"#;
        assert!(is_coredevice_error_10004_message(real_ios_27_detail));
        assert_eq!(
            extract_coredevice_error_code(real_ios_27_detail),
            Some(10004)
        );

        assert!(is_coredevice_error_10004_message(
            "CoreDeviceError domain code 10004"
        ));
        assert!(!is_coredevice_error_10004_message(
            "CoreDeviceError domain code 100042"
        ));
        assert!(!is_coredevice_error_10004_message(
            "connection reset by peer"
        ));

        let mapped = map_launch_idevice_error(
            "kr.co.ypbooks.mapp",
            idevice::IdeviceError::CoreDevice(
                idevice::services::core_device::CoreDeviceError::DeviceError(
                    real_ios_27_detail.into(),
                ),
            ),
        );
        match mapped {
            ProtocolError::AppLaunchFailed {
                ref bundle_id,
                code,
                ..
            } => {
                assert_eq!(bundle_id, "kr.co.ypbooks.mapp");
                assert_eq!(code, Some(10004));
            }
            other => panic!("expected AppLaunchFailed, got {other:?}"),
        }
        assert!(is_coredevice_launch_pid_error(&mapped));

        let mapped_locked = map_launch_idevice_error(
            "kr.co.ypbooks.mapp",
            idevice::IdeviceError::CoreDevice(
                idevice::services::core_device::CoreDeviceError::DeviceError(
                    "Unable to launch because device is locked".into(),
                ),
            ),
        );
        assert!(matches!(mapped_locked, ProtocolError::DeviceLocked { .. }));
    }

    #[tokio::test]
    async fn launch_app_kill_existing_retries_once_with_false_on_coredevice_10004() {
        struct MockLauncher {
            results: std::collections::VecDeque<ProtocolResult<u32>>,
            seen_kill_existing: Vec<bool>,
        }

        impl LaunchAppAttempt for MockLauncher {
            async fn try_launch(&mut self, kill_existing: bool) -> ProtocolResult<u32> {
                self.seen_kill_existing.push(kill_existing);
                self.results.pop_front().unwrap()
            }
        }

        let err_10004 = || {
            ProtocolError::AppLaunchFailed {
            bundle_id: "kr.co.ypbooks.mapp".into(),
            code: Some(10004),
            message: "The process identifier of the launched application could not be determined. It may have already terminated.".into(),
        }
        };

        // 1. kill_existing=true hits 10004 -> retries once with kill_existing=false and succeeds!
        let mut mock_ok = MockLauncher {
            results: std::collections::VecDeque::from([Err(err_10004()), Ok(4321)]),
            seen_kill_existing: Vec::new(),
        };
        let pid = launch_app_with_kill_existing_retry(&mut mock_ok, true, Duration::ZERO)
            .await
            .unwrap();
        assert_eq!(pid, 4321);
        assert_eq!(mock_ok.seen_kill_existing, vec![true, false]);

        // 2. Both attempts return 10004 -> stops after exactly 1 retry and surfaces AppLaunchFailed.
        let mut mock_both_fail = MockLauncher {
            results: std::collections::VecDeque::from([Err(err_10004()), Err(err_10004())]),
            seen_kill_existing: Vec::new(),
        };
        let err = launch_app_with_kill_existing_retry(&mut mock_both_fail, true, Duration::ZERO)
            .await
            .unwrap_err();
        assert!(matches!(
            err,
            ProtocolError::AppLaunchFailed {
                code: Some(10004),
                ..
            }
        ));
        assert_eq!(mock_both_fail.seen_kill_existing, vec![true, false]);

        // 3. kill_existing=false hitting 10004 does NOT retry.
        let mut mock_no_kill = MockLauncher {
            results: std::collections::VecDeque::from([Err(err_10004())]),
            seen_kill_existing: Vec::new(),
        };
        let err = launch_app_with_kill_existing_retry(&mut mock_no_kill, false, Duration::ZERO)
            .await
            .unwrap_err();
        assert!(is_coredevice_launch_pid_error(&err));
        assert_eq!(mock_no_kill.seen_kill_existing, vec![false]);

        // 4. Transport Timeout does NOT retry blindly.
        let mut mock_timeout = MockLauncher {
            results: std::collections::VecDeque::from([Err(ProtocolError::Timeout(
                "launch timed out".into(),
            ))]),
            seen_kill_existing: Vec::new(),
        };
        let err = launch_app_with_kill_existing_retry(&mut mock_timeout, true, Duration::ZERO)
            .await
            .unwrap_err();
        assert!(matches!(err, ProtocolError::Timeout(_)));
        assert_eq!(mock_timeout.seen_kill_existing, vec![true]);
    }

    #[test]
    fn tunnel_mss_caps_usb_lan_wifi_and_tailscale_cleanly() {
        assert_eq!(USB_TUNNEL_MSS, 8132);
        // Tailscale IPv4 & IPv6 clamp to 1220 even when advertised MTU is 1500/8192.
        assert_eq!(compute_wifi_tunnel_mss("100.64.12.34", 8192), 1220);
        assert_eq!(compute_wifi_tunnel_mss("fd7a:115c:a1e0::1", 1500), 1220);
        // Standard LAN Wi-Fi clamps to 1440 even when advertised MTU is 8192.
        assert_eq!(compute_wifi_tunnel_mss("192.168.1.42", 8192), 1440);
        assert_eq!(compute_wifi_tunnel_mss("fe80::1%en0", 8192), 1440);
        // Smaller advertised MTU is respected down to MIN_TUNNEL_MSS (536).
        assert_eq!(compute_wifi_tunnel_mss("192.168.1.42", 1000), 940);
        assert_eq!(compute_wifi_tunnel_mss("192.168.1.42", 200), 536);
        assert_eq!(compute_wifi_tunnel_mss("100.64.1.2", 0), 1220);
    }

    #[test]
    fn darwin_notification_ax_invalidation_only_triggers_for_ui_relevant_events() {
        assert!(darwin_notification_invalidates_ax(
            &DarwinNotificationName::FrontmostAppChanged
        ));
        assert!(darwin_notification_invalidates_ax(
            &DarwinNotificationName::SpringBoardLockState
        ));
        assert!(darwin_notification_invalidates_ax(
            &DarwinNotificationName::SpringBoardHasBlankedScreen
        ));
        assert!(darwin_notification_invalidates_ax(
            &DarwinNotificationName::KeybagLockStatus
        ));

        assert!(!darwin_notification_invalidates_ax(
            &DarwinNotificationName::RingerState
        ));
        assert!(!darwin_notification_invalidates_ax(
            &DarwinNotificationName::ApplicationInstalled
        ));
        assert!(!darwin_notification_invalidates_ax(
            &DarwinNotificationName::Custom("com.example.noise".into())
        ));
    }

    #[test]
    fn darwin_generation_lock_cache_respects_generations_dirty_flag_and_ttl() {
        let now = std::time::Instant::now();
        let entry = CachedLockClassification {
            classification: EffectiveLockClassification::Unlocked,
            lock_generation: 3,
            backlight_generation: 5,
            cached_at: now,
        };
        let clean_snap = DarwinPushSnapshot {
            lock_state_dirty: false,
            ..DarwinPushSnapshot::default()
        };
        let dirty_snap = DarwinPushSnapshot {
            lock_state_dirty: true,
            ..DarwinPushSnapshot::default()
        };

        assert!(cached_lock_is_valid(
            &entry,
            true,
            &clean_snap,
            3,
            5,
            now + Duration::from_secs(5),
            LOCK_CACHE_TTL
        ));
        // Dead push task invalidates cache.
        assert!(!cached_lock_is_valid(
            &entry,
            false,
            &clean_snap,
            3,
            5,
            now,
            LOCK_CACHE_TTL
        ));
        // Dirty snapshot invalidates cache.
        assert!(!cached_lock_is_valid(
            &entry,
            true,
            &dirty_snap,
            3,
            5,
            now,
            LOCK_CACHE_TTL
        ));
        // Generation bump invalidates cache.
        assert!(!cached_lock_is_valid(
            &entry,
            true,
            &clean_snap,
            4,
            5,
            now,
            LOCK_CACHE_TTL
        ));
        assert!(!cached_lock_is_valid(
            &entry,
            true,
            &clean_snap,
            3,
            6,
            now,
            LOCK_CACHE_TTL
        ));
        // TTL expiry invalidates cache.
        assert!(!cached_lock_is_valid(
            &entry,
            true,
            &clean_snap,
            3,
            5,
            now + Duration::from_secs(31),
            LOCK_CACHE_TTL
        ));
    }

    #[test]
    fn drag_trajectory_uses_monotonic_ease_out_deceleration() {
        let pts = plan_drag_trajectory(10_000, 50_000, 10_000, 10_000, 10);
        assert_eq!(pts.len(), 11);
        assert_eq!(pts[0], (10_000, 50_000));
        assert_eq!(*pts.last().unwrap(), (10_000, 10_000));

        // Ease-out moves faster at the start and decelerates toward the end.
        let first_delta = pts[0].1 - pts[1].1;
        let last_delta = pts[9].1 - pts[10].1;
        assert!(
            first_delta > last_delta * 3,
            "expected ease-out deceleration (first_delta={first_delta}, last_delta={last_delta})"
        );
        // Monotonic non-increasing Y from 50_000 down to 10_000.
        for pair in pts.windows(2) {
            assert!(pair[0].1 >= pair[1].1);
        }
    }

    #[test]
    fn pinch_contacts_use_zero_based_ids_and_four_lift_settle_frames() {
        let frames = plan_pinch_contacts(32_768, 32_768, 2.0, 0.0, 10);
        // 11 motion frames (0..=10) + 4 lift settle frames = 15 total frames.
        assert_eq!(frames.len(), 11 + PINCH_LIFT_SETTLE_FRAMES);

        for frame in &frames {
            assert_eq!(frame[0].identity, 0);
            assert_eq!(frame[1].identity, 1);
            assert!(frame[0].touching);
            assert!(frame[1].touching);
        }

        // Scale 2.0 spreads the two fingers apart from start to end.
        let start_span = frames[0][1].x.abs_diff(frames[0][0].x);
        let end_span = frames[10][1].x.abs_diff(frames[10][0].x);
        assert!(end_span > start_span);

        // Final 4 frames are stationary hold frames matching frame[10].
        let target = frames[10];
        for settle_frame in &frames[11..] {
            assert_eq!(settle_frame[0].x, target[0].x);
            assert_eq!(settle_frame[0].y, target[0].y);
            assert_eq!(settle_frame[1].x, target[1].x);
            assert_eq!(settle_frame[1].y, target[1].y);
        }
    }

    #[test]
    fn parses_active_display_ids_for_foldable_and_single_display_devices() {
        let foldable = serde_json::json!({
            "displays": [
                { "displayId": 1, "uniqueId": "COVER-UID-1", "primary": true, "active": false },
                { "displayId": 2, "uniqueId": "INNER-UID-2", "primary": false, "active": true }
            ]
        });
        assert_eq!(
            parse_active_display_ids(&foldable),
            (Some(2), Some("INNER-UID-2".to_owned()))
        );

        let single = serde_json::json!({
            "displays": [
                { "displayId": 1, "uniqueID": "MAIN-UID-1", "primary": true }
            ]
        });
        assert_eq!(
            parse_active_display_ids(&single),
            (Some(1), Some("MAIN-UID-1".to_owned()))
        );
    }

    #[test]
    fn resolves_deepest_app_bundle_prefix_and_caches_hits_and_misses() {
        let app_paths = vec![
            (
                "/var/containers/Bundle/Application/AAA".to_owned(),
                "com.example.parent".to_owned(),
            ),
            (
                "/var/containers/Bundle/Application/AAA/App.app/PlugIns/Ext.appex".to_owned(),
                "com.example.parent.ext".to_owned(),
            ),
        ];
        assert_eq!(
            resolve_bundle_id_from_exe_path(
                "/var/containers/Bundle/Application/AAA/App.app/PlugIns/Ext.appex/Ext",
                &app_paths
            ),
            Some("com.example.parent.ext".to_owned())
        );
        assert_eq!(
            resolve_bundle_id_from_exe_path(
                "/System/Library/CoreServices/SpringBoard.app/SpringBoard",
                &app_paths
            ),
            Some("com.apple.springboard".to_owned())
        );

        let now = std::time::Instant::now();
        let mut cache = ProcessBundleCache::default();
        cache.insert_pid(101, Some("com.example.app".to_owned()), now);
        cache.insert_pid(202, None, now);
        assert_eq!(cache.get_pid(101, now), Some(Some("com.example.app")));
        assert_eq!(cache.get_pid(202, now), Some(None));
        // Miss expires after 10s while hit remains valid up to 60s.
        let after_15s = now + Duration::from_secs(15);
        assert_eq!(cache.get_pid(101, after_15s), Some(Some("com.example.app")));
        assert_eq!(cache.get_pid(202, after_15s), None);
    }

    #[test]
    fn pair_verify_failed_classifier_distinguishes_rejection_from_transient_errors() {
        assert!(is_pair_verify_failed_error(
            "RemotePairingError::PairVerifyFailed"
        ));
        assert!(is_pair_verify_failed_error("pair verify failed for device"));
        assert!(is_pair_verify_failed_error("invalid pairing record"));
        assert!(!is_pair_verify_failed_error(
            "connection timed out after 15s"
        ));
        assert!(!is_pair_verify_failed_error(
            "connection refused (os error 111)"
        ));
        assert!(!is_pair_verify_failed_error("network is unreachable"));
    }

    #[test]
    fn detects_coredevice_699_2_push_and_motion_capabilities() {
        let caps = CoreDevicePushCapabilities::from_advertised_names([
            crate::push_engine::COREDEVICE_FEATURE_DISPLAY_INFO_UPDATES,
            crate::push_engine::COREDEVICE_FEATURE_FETCH_DDI_METADATA,
            crate::push_engine::DTMOTIOND_SERVICE,
        ]);
        assert!(caps.display_info_updates);
        assert!(caps.fetch_ddi_metadata);
        assert!(caps.motion_service);
        assert!(!caps.observe_darwin_notification);
        assert!(!caps.stream_process_list);
    }

    #[test]
    fn classifies_ios_27_screenshot_format_rejection_and_transient_errors() {
        let format_err = ProtocolError::Service {
            service: "screencaptureservice".into(),
            message: "NSCocoaErrorDomain code 4864: Cannot initialize ScreenshotImageFormat from invalid String value jpeg".into(),
        };
        assert!(is_screenshot_format_rejected_error(&format_err));
        assert!(!is_transient_screenshot_error(&format_err));

        let jpeg_err = ProtocolError::Connection("invalid String value jpeg".into());
        assert!(is_screenshot_format_rejected_error(&jpeg_err));
        assert!(!is_transient_screenshot_error(&jpeg_err));

        let socket_err = ProtocolError::Connection("device socket io failed".into());
        assert!(!is_screenshot_format_rejected_error(&socket_err));
        assert!(is_transient_screenshot_error(&socket_err));

        let timeout_err = ProtocolError::Timeout("screenshot timed out after 45.0s".into());
        assert!(is_transient_screenshot_error(&timeout_err));

        let io_err = ProtocolError::Io(std::io::Error::new(
            std::io::ErrorKind::BrokenPipe,
            "broken pipe",
        ));
        assert!(is_transient_screenshot_error(&io_err));

        let unimpl = ProtocolError::Service {
            service: "deviceinfo".into(),
            message: "CoreDevice.ActionError code 2: com.apple.coredevice.feature.getlockstate is not implemented".into(),
        };
        assert!(is_getlockstate_unimplemented_error(&unimpl));
        let transient = ProtocolError::Timeout("getlockstate timed out".into());
        assert!(!is_getlockstate_unimplemented_error(&transient));
    }

    #[test]
    fn ax_backoff_scales_exponentially_and_classifies_fatal_hid_gate_socket_errors() {
        assert_eq!(ax_backoff_cooldown(1), Duration::from_secs(60));
        assert_eq!(ax_backoff_cooldown(2), Duration::from_secs(300));
        assert_eq!(ax_backoff_cooldown(3), Duration::from_secs(900));
        assert_eq!(ax_backoff_cooldown(9), Duration::from_secs(900));

        assert!(is_fatal_hid_gate_socket_error(&ProtocolError::Connection(
            "device socket io failed".into()
        )));
        assert!(is_fatal_hid_gate_socket_error(&ProtocolError::Timeout(
            "start_media_stream timed out".into()
        )));
        assert!(!is_fatal_hid_gate_socket_error(&ProtocolError::Service {
            service: "displayservice".into(),
            message: "CoreDevice 9022 busy".into(),
        }));
    }

    #[test]
    fn parse_display_info_fields_orients_landscape_dimensions_and_device_class_serializes_cleanly()
    {
        // Live iPad Air 4 CoreDevice display_info payload: hardware portrait panel [1640, 2360]
        // with `currentDeviceOrientation: "landscapeLeft"`.
        let ipad_landscape = serde_json::json!({
            "displays": [{
                "primary": true,
                "currentMode": { "size": [1640, 2360], "scale": 2.0 }
            }],
            "orientation": { "currentDeviceOrientation": "landscapeLeft" }
        });
        let (sw, sh, pw, ph, scale, orient) = parse_display_info_fields(&ipad_landscape);
        assert_eq!(sw, Some(2360));
        assert_eq!(sh, Some(1640));
        assert_eq!(pw, Some(1180));
        assert_eq!(ph, Some(820));
        assert_eq!(scale, Some(2.0));
        assert_eq!(orient, Orientation::LandscapeLeft);

        let iphone_portrait = serde_json::json!({
            "displays": [{
                "primary": true,
                "currentMode": { "size": [1179, 2556], "scale": 3.0 }
            }],
            "orientation": { "currentDeviceOrientation": "portrait" }
        });
        let (sw, sh, pw, ph, scale, orient) = parse_display_info_fields(&iphone_portrait);
        assert_eq!(sw, Some(1179));
        assert_eq!(sh, Some(2556));
        assert_eq!(pw, Some(393));
        assert_eq!(ph, Some(852));
        assert_eq!(scale, Some(3.0));
        assert_eq!(orient, Orientation::Portrait);

        // DeviceClass serializes as canonical "ipad"/"iphone" and accepts legacy "i_pad"/"i_phone".
        assert_eq!(
            serde_json::to_string(&DeviceClass::IPad).unwrap(),
            "\"ipad\""
        );
        assert_eq!(
            serde_json::to_string(&DeviceClass::IPhone).unwrap(),
            "\"iphone\""
        );
        assert_eq!(
            serde_json::from_str::<DeviceClass>("\"i_pad\"").unwrap(),
            DeviceClass::IPad
        );
        assert_eq!(
            serde_json::from_str::<DeviceClass>("\"i_phone\"").unwrap(),
            DeviceClass::IPhone
        );
    }

    #[test]
    fn resample_stroke_path_preserves_endpoints_and_uniform_arc_spacing() {
        // Right-angle L-path: (10000, 10000) -> (30000, 10000) -> (30000, 30000), total length 40000.
        let pts = vec![(10_000, 10_000), (30_000, 10_000), (30_000, 30_000)];
        let resampled = resample_stroke_path(&pts, 5);
        assert_eq!(resampled.len(), 5);
        assert_eq!(resampled[0], (10_000, 10_000));
        assert_eq!(resampled[1], (20_000, 10_000));
        assert_eq!(resampled[2], (30_000, 10_000));
        assert_eq!(resampled[3], (30_000, 20_000));
        assert_eq!(resampled[4], (30_000, 30_000));

        // Degenerate zero-length path returns clean 2-point endpoints without NaN/panic.
        let zero = resample_stroke_path(&[(500, 500), (500, 500)], 20);
        assert_eq!(zero, vec![(500, 500), (500, 500)]);
    }

    #[test]
    fn resample_stroke_path_with_corners_dwells_on_sharp_vertices_and_keeps_smooth_curves_fluid() {
        // Sharp 90-degree square: exact corners hit with 2 dwell repeats each (3 copies at interior corners).
        let square = vec![
            (10_000, 10_000),
            (30_000, 10_000),
            (30_000, 30_000),
            (10_000, 30_000),
            (10_000, 10_000),
        ];
        let sharp = resample_stroke_path_with_corners(&square, 20, 2);
        assert_eq!(sharp.first().copied(), Some((10_000, 10_000)));
        assert_eq!(sharp.last().copied(), Some((10_000, 10_000)));
        // Every interior corner must appear consecutively 3 times (arrival + 2 dwell frames).
        for corner in [(30_000, 10_000), (30_000, 30_000), (10_000, 30_000)] {
            let max_run = sharp
                .chunk_by(|a, b| a == b)
                .filter(|run| run[0] == corner)
                .map(|run| run.len())
                .max()
                .unwrap_or(0);
            assert_eq!(
                max_run, 3,
                "expected 3 consecutive frames at corner {corner:?}"
            );
        }

        // Smooth 72-point circle (5° per turn << 40°): zero dwell frames added, exact target count.
        let circle: Vec<(u16, u16)> = (0..=72)
            .map(|i| {
                let a = (2.0 * std::f64::consts::PI * i as f64) / 72.0;
                (
                    (32000.0 + 10000.0 * a.cos()).round() as u16,
                    (32000.0 + 10000.0 * a.sin()).round() as u16,
                )
            })
            .collect();
        let fluid = resample_stroke_path_with_corners(&circle, 72, 2);
        assert_eq!(fluid.len(), 72);
    }

    #[test]
    fn default_stroke_samples_adapts_to_straight_polygon_and_curve_geometry() {
        // 1. Short 2-point straight ray -> compact 3 samples (not inflated by dur * 90).
        let short_ray = [(10_000, 10_000), (14_000, 10_000)];
        assert_eq!(default_stroke_samples(&short_ray, 0.30), 3);

        // 2. Full-screen diagonal 2-point straight line -> capped at 6 samples.
        let long_diag = [(0, 0), (65_000, 65_000)];
        assert_eq!(default_stroke_samples(&long_diag, 0.50), 6);

        // 3. Collinear 3-point straight segment -> treated as straight line.
        let collinear = [(10_000, 10_000), (12_000, 10_000), (14_000, 10_000)];
        assert_eq!(default_stroke_samples(&collinear, 0.40), 3);

        // 4. Piecewise-straight square -> tangent-anchored per-edge samples (4..=8 per edge),
        // crisp for PencilKit corners yet still far lighter than dur * 90 (= 72).
        let square = [
            (10_000, 10_000),
            (22_000, 10_000),
            (22_000, 22_000),
            (10_000, 22_000),
            (10_000, 10_000),
        ];
        let sq_samples = default_stroke_samples(&square, 0.80);
        assert!(
            (16..=32).contains(&sq_samples),
            "expected crisp tangent-anchored polygon sampling, got {sq_samples}"
        );
        // Every side of the square must carry interior tangent points (not bare corner-to-corner jumps).
        let sq_traj = resample_stroke_path_with_corners(&square, sq_samples, 2);
        assert!(
            sq_traj.len() >= 22,
            "expected >= 22 trajectory frames for sharp square with interior edge points, got {}",
            sq_traj.len()
        );

        // 5. Smooth 36-point circle -> preserves fluid >= 36 samples.
        let circle: Vec<(u16, u16)> = (0..=36)
            .map(|i| {
                let a = (2.0 * std::f64::consts::PI * i as f64) / 36.0;
                (
                    (32_000.0 + 10_000.0 * a.cos()).round() as u16,
                    (32_000.0 + 10_000.0 * a.sin()).round() as u16,
                )
            })
            .collect();
        let circle_samples = default_stroke_samples(&circle, 0.40);
        assert!(
            circle_samples >= 36,
            "expected smooth circle sampling >= 36, got {circle_samples}"
        );
    }

    #[test]
    fn stroke_batch_timeout_extra_scales_with_frame_count() {
        let mut strokes = Vec::new();
        for _ in 0..40 {
            strokes.push(StrokeSegment {
                points: vec![(10_000, 10_000), (20_000, 20_000)],
                duration_secs: 0.05,
                samples: Some(25),
                after_ms: None,
            });
        }
        // 40 strokes * (25 contact + 1 release) = 1040 HID frames.
        assert_eq!(estimate_stroke_batch_frames(&strokes), 1040);
        let extra = stroke_batch_timeout_extra(&strokes, 12);
        // Frame headroom (1040 * 35ms = 36.4s) must dominate short nominal duration (~3.6s).
        assert!(
            extra >= Duration::from_secs(36),
            "expected frame-aware timeout >= 36s, got {extra:?}"
        );
    }

    #[test]
    fn effective_stroke_duration_enforces_60hz_floor_for_micro_loops_without_slowing_lines() {
        // 2-point straight line keeps fast 40-50 ms timing.
        let line = [(10_000, 10_000), (14_000, 10_000)];
        assert!((effective_stroke_duration(&line, 0.05) - 0.05).abs() < 1e-9);
        assert!((effective_stroke_duration(&line, 0.01) - 0.04).abs() < 1e-9);

        // 9-point closed micro-'O' loop requested at 50 ms is raised to the 120 ms 60 Hz floor.
        let micro_o = [
            (10_015, 10_000),
            (10_085, 10_000),
            (10_100, 10_020),
            (10_100, 10_080),
            (10_085, 10_100),
            (10_015, 10_100),
            (10_000, 10_080),
            (10_000, 10_020),
            (10_015, 10_000),
        ];
        assert!(
            effective_stroke_duration(&micro_o, 0.05) >= 0.119,
            "expected >= 120 ms floor for 9-vertex closed micro-loop"
        );
        // Longer explicit durations pass through unchanged.
        assert!((effective_stroke_duration(&micro_o, 0.45) - 0.45).abs() < 1e-9);
    }

    #[test]
    fn micro_stroke_detection_and_seam_extension_target_only_compact_glyphs() {
        // 2-point straight lines never trigger micro-latching even when tiny.
        let tiny_line = [(10_000, 10_000), (10_300, 10_000)];
        assert!(!is_micro_stroke(&tiny_line));
        assert_eq!(micro_loop_seam_extension(&tiny_line), None);

        // Large closed polygon (> 2200 HID units) stays on the fast non-micro path.
        let big_box = [
            (10_000, 10_000),
            (20_000, 10_000),
            (20_000, 20_000),
            (10_000, 20_000),
            (10_000, 10_000),
        ];
        assert!(!is_micro_stroke(&big_box));
        assert_eq!(micro_loop_seam_extension(&big_box), None);

        // Open compact micro-glyph ('F' stroke) gets active contact-latch, no loop seam extension.
        let micro_f = [(10_400, 10_000), (10_000, 10_000), (10_000, 10_900)];
        assert!(is_micro_stroke(&micro_f));
        assert_eq!(micro_loop_seam_extension(&micro_f), None);

        // Closed compact micro-loop ('0' at 12x20 px) gets both active contact-latch and seam overlap.
        let micro_zero = [
            (10_056, 10_000),
            (10_305, 10_000),
            (10_361, 10_160),
            (10_361, 10_719),
            (10_305, 10_879),
            (10_056, 10_879),
            (10_000, 10_719),
            (10_000, 10_160),
            (10_056, 10_000),
        ];
        assert!(is_micro_stroke(&micro_zero));
        assert_eq!(
            micro_loop_seam_extension(&micro_zero),
            Some((10_305, 10_000))
        );
    }

    #[test]
    fn inline_tap_and_sleep_timeline_steps_budget_frames_and_popover_delays() {
        let timeline = vec![
            StrokeSegment::tap(45_588, 4_278, 0.04, Some(180)), // open color wheel
            StrokeSegment::tap(42_000, 20_000, 0.04, Some(60)), // pick swatch
            StrokeSegment::tap(13_890, 61_217, 0.04, Some(360)), // dismiss popover
            StrokeSegment::sleep_ms(100),
            StrokeSegment {
                points: vec![(10_000, 10_000), (20_000, 10_000)],
                duration_secs: 0.10,
                samples: Some(4),
                after_ms: Some(20),
            },
        ];
        // 3 inline taps (2 frames each = 6) + 0 sleep frames + 1 stroke (4 contact + 1 release = 5) = 11 frames.
        assert_eq!(estimate_stroke_batch_frames(&timeline), 11);
        let extra = stroke_batch_timeout_extra(&timeline, 12);
        // Must include explicit popover waits (180 + 60 + 360 + 100 + 20 = 720ms) + holds + stroke >= 900ms.
        assert!(
            extra >= Duration::from_millis(900),
            "expected inline timeline timeout budget >= 900ms, got {extra:?}"
        );
    }

    #[test]
    fn micro_stroke_tail_anchor_and_post_resample_pacing_prevent_omega_clipping() {
        // 7-vertex sharp 'ω' mouth (~44x14 px on 2360x1640 iPad -> ~1222x559 HID units).
        let omega = [
            (20_000, 30_000),
            (20_222, 30_559),
            (20_472, 30_559),
            (20_611, 30_140),
            (20_750, 30_559),
            (21_000, 30_559),
            (21_222, 30_000),
        ];
        assert!(is_micro_stroke(&omega));
        let prepared = prepare_stroke_trajectory(&omega, 0.16, None);
        assert!(prepared.micro_latch);
        // Must preserve exact final right-wing endpoint and pace >= 12ms per motion step.
        assert_eq!(prepared.trajectory.last().copied(), Some((21_222, 30_000)));
        let min_paced = (prepared.trajectory.len() - 1) as f64 * 0.012;
        assert!(
            prepared.duration_secs + 1e-9 >= min_paced.min(0.60),
            "expected post-resample pacing >= {min_paced:.3}s for {} trajectory frames, got {:.3}s",
            prepared.trajectory.len(),
            prepared.duration_secs
        );
        // Frame estimate must account for trajectory + 1 release + 4 start latch + 2 tail anchor.
        let seg = StrokeSegment {
            points: omega.to_vec(),
            duration_secs: 0.16,
            samples: None,
            after_ms: None,
        };
        assert_eq!(
            estimate_stroke_batch_frames(&[seg]),
            prepared.trajectory.len() + 7
        );
    }

    #[test]
    fn tight_preflight_ax_probes_do_not_trip_circuit_breaker() {
        assert!(!should_trip_ax_circuit_breaker(Duration::from_millis(400)));
        assert!(!should_trip_ax_circuit_breaker(Duration::from_millis(600)));
        assert!(!should_trip_ax_circuit_breaker(Duration::from_millis(1499)));
        assert!(should_trip_ax_circuit_breaker(Duration::from_millis(1500)));
        assert!(should_trip_ax_circuit_breaker(Duration::from_millis(1800)));
        assert!(should_trip_ax_circuit_breaker(Duration::from_millis(2500)));
    }

    #[test]
    fn ax_circuit_breaker_uses_soft_cooldown_after_prior_success_and_escalates_on_consecutive_timeouts()
     {
        // Never-succeeded session (AX-unresponsive iOS build): immediate 60s -> 5m -> 15m.
        assert_eq!(
            ax_backoff_cooldown_for_session(1, false),
            Duration::from_secs(60)
        );
        assert_eq!(
            ax_backoff_cooldown_for_session(2, false),
            Duration::from_secs(300)
        );
        assert_eq!(
            ax_backoff_cooldown_for_session(3, false),
            Duration::from_secs(900)
        );

        // Previously-healthy session: 3s soft cooldown on 1st spike, 60s on 2nd consecutive.
        assert_eq!(
            ax_backoff_cooldown_for_session(1, true),
            AX_TRANSIENT_SOFT_COOLDOWN
        );
        assert_eq!(
            ax_backoff_cooldown_for_session(2, true),
            Duration::from_secs(60)
        );
        assert_eq!(
            ax_backoff_cooldown_for_session(3, true),
            Duration::from_secs(300)
        );
        assert_eq!(
            ax_backoff_cooldown_for_session(4, true),
            Duration::from_secs(900)
        );

        let t0 = std::time::Instant::now();
        let mut breaker = AxCircuitBreakerState::default();

        // 1) Never succeeded: 1st timeout arms 60s, reset_transient clears it, 2nd sticks.
        assert_eq!(breaker.note_timeout_at(t0), Duration::from_secs(60));
        assert!(breaker.is_unhealthy_at(t0 + Duration::from_secs(30)));
        breaker.reset_transient();
        assert!(!breaker.is_unhealthy_at(t0 + Duration::from_secs(1)));

        assert_eq!(breaker.note_timeout_at(t0), Duration::from_secs(60));
        assert_eq!(breaker.note_timeout_at(t0), Duration::from_secs(300));
        breaker.reset_transient();
        assert!(breaker.is_unhealthy_at(t0 + Duration::from_secs(120)));

        // 2) After AX succeeds at least once: 1st spike arms only 3s soft cooldown.
        breaker.mark_succeeded();
        assert!(!breaker.is_unhealthy_at(t0));
        assert!(!breaker.has_prior_timeout_streak());

        assert_eq!(breaker.note_timeout_at(t0), AX_TRANSIENT_SOFT_COOLDOWN);
        assert!(breaker.is_unhealthy_at(t0 + Duration::from_secs(1)));
        assert!(!breaker.is_unhealthy_at(t0 + Duration::from_secs(4)));
        assert!(breaker.has_prior_timeout_streak());

        // Recovery clears streak while preserving `ever_succeeded`.
        breaker.mark_succeeded();
        assert!(!breaker.has_prior_timeout_streak());
        assert_eq!(breaker.note_timeout_at(t0), AX_TRANSIENT_SOFT_COOLDOWN);

        // 2nd consecutive full-budget timeout escalates to 60s; leaving app still clears it.
        assert_eq!(breaker.note_timeout_at(t0), Duration::from_secs(60));
        assert!(breaker.is_unhealthy_at(t0 + Duration::from_secs(30)));
        breaker.reset_transient();
        assert!(!breaker.is_unhealthy_at(t0 + Duration::from_secs(1)));

        // 3rd consecutive timeout (300s) is NOT cleared by transient app-switch reset.
        assert_eq!(breaker.note_timeout_at(t0), AX_TRANSIENT_SOFT_COOLDOWN);
        assert_eq!(breaker.note_timeout_at(t0), Duration::from_secs(60));
        assert_eq!(breaker.note_timeout_at(t0), Duration::from_secs(300));
        breaker.reset_transient();
        assert!(breaker.is_unhealthy_at(t0 + Duration::from_secs(120)));
    }

    #[test]
    fn process_exe_matches_bundle_handles_mismatched_app_name_like_toss() {
        let toss_bundle = "/private/var/containers/Bundle/Application/11111111-2222-3333-4444-555555555555/Toss.app";
        let toss_exe = "file:///var/containers/Bundle/Application/11111111-2222-3333-4444-555555555555/Toss.app/Toss";
        let kb_exe = "/private/var/containers/Bundle/Application/AAAAAAAA-BBBB-CCCC-DDDD-EEEEEEEEEEEE/KBBank.app/KBBank";

        // Exact installed path matches Toss even though bundle ID ends in `.cash` (not `Toss`).
        assert!(process_exe_matches_bundle(
            toss_exe,
            "com.vivarepublica.cash",
            &[toss_bundle.to_string()]
        ));
        assert!(!process_exe_matches_bundle(
            kb_exe,
            "com.vivarepublica.cash",
            &[toss_bundle.to_string()]
        ));

        // Fallback when no installed path is known still matches standard `<leaf>.app` apps.
        assert!(process_exe_matches_bundle(
            "/Applications/Preferences.app/Preferences",
            "com.apple.Preferences",
            &[]
        ));

        // `resolve_bundle_id_from_exe_path` normalizes `file://` and `/private` consistently.
        let app_paths = vec![(
            toss_bundle.to_string(),
            "com.vivarepublica.cash".to_string(),
        )];
        assert_eq!(
            resolve_bundle_id_from_exe_path(toss_exe, &app_paths).as_deref(),
            Some("com.vivarepublica.cash")
        );
    }

    #[test]
    fn touch_transport_parsing_resolution_and_indigo_normalization() {
        assert_eq!(parse_touch_transport(None), TouchTransport::Auto);
        assert_eq!(parse_touch_transport(Some("")), TouchTransport::Auto);
        assert_eq!(parse_touch_transport(Some("auto")), TouchTransport::Auto);
        assert_eq!(
            parse_touch_transport(Some("INDIGO")),
            TouchTransport::Indigo
        );
        assert_eq!(
            parse_touch_transport(Some("indigo-digitizer")),
            TouchTransport::Indigo
        );
        assert_eq!(
            parse_touch_transport(Some("universal")),
            TouchTransport::Universal
        );
        assert_eq!(
            parse_touch_transport(Some("touchscreen")),
            TouchTransport::Universal
        );
        assert_eq!(
            parse_touch_transport(Some("unknown-mode")),
            TouchTransport::Auto
        );

        assert_eq!(
            resolve_touch_transport_with_indigo_available(TouchTransport::Auto, true),
            TouchTransport::Indigo
        );
        assert_eq!(
            resolve_touch_transport_with_indigo_available(TouchTransport::Auto, false),
            TouchTransport::Universal
        );
        assert_eq!(
            resolve_touch_transport_with_indigo_available(TouchTransport::Indigo, false),
            TouchTransport::Indigo
        );
        assert_eq!(
            resolve_touch_transport_with_indigo_available(TouchTransport::Universal, true),
            TouchTransport::Universal
        );

        assert_eq!(hid_u16_to_indigo_normalized(0, 0), (0.0, 0.0));
        assert_eq!(hid_u16_to_indigo_normalized(65_535, 65_535), (1.0, 1.0));
        let (nx, ny) = hid_u16_to_indigo_normalized(55_243, 61_559);
        assert!((nx - 0.84295).abs() < 1e-4, "nx={nx}");
        assert!((ny - 0.93933).abs() < 1e-4, "ny={ny}");
    }

    #[test]
    fn stale_pasteboard_pool_retry_predicate_retries_cached_stream_errors_only() {
        let io_err = ProtocolError::Io(std::io::Error::new(
            std::io::ErrorKind::BrokenPipe,
            "stale stream",
        ));
        let conn_err = ProtocolError::Connection("xpc stream closed".into());
        let svc_err = ProtocolError::Service {
            service: "com.apple.coredevice.pasteboardservice".into(),
            message: "EOF".into(),
        };
        let timeout_err = ProtocolError::Timeout("pull timed out".into());
        let invalid_err = ProtocolError::InvalidArgument("too large".into());
        let unsupported_err = ProtocolError::Unsupported("not supported".into());
        let locked_err = ProtocolError::DeviceLocked {
            operation: "pasteboard".into(),
        };

        // Cached pool + non-timeout stream/service/connection error -> reconnect once.
        assert!(should_retry_stale_pasteboard_pool(true, &io_err));
        assert!(should_retry_stale_pasteboard_pool(true, &conn_err));
        assert!(should_retry_stale_pasteboard_pool(true, &svc_err));

        // Freshly opened pool -> never loop/retry again.
        assert!(!should_retry_stale_pasteboard_pool(false, &io_err));
        assert!(!should_retry_stale_pasteboard_pool(false, &conn_err));
        assert!(!should_retry_stale_pasteboard_pool(false, &svc_err));

        // Timeouts / argument / policy / lock errors -> never retry even if cached.
        assert!(!should_retry_stale_pasteboard_pool(true, &timeout_err));
        assert!(!should_retry_stale_pasteboard_pool(true, &invalid_err));
        assert!(!should_retry_stale_pasteboard_pool(true, &unsupported_err));
        assert!(!should_retry_stale_pasteboard_pool(true, &locked_err));
    }

    #[test]
    fn pasteboard_backup_reconnect_budget_caps_at_two_seconds_and_reserves_hid_headroom() {
        // Large remaining deadline is capped at 2s.
        assert_eq!(
            pasteboard_backup_reconnect_budget(Duration::from_secs(10)),
            Duration::from_secs(2)
        );
        // Tight remaining deadline reserves half for ASCII HID fallback.
        assert_eq!(
            pasteboard_backup_reconnect_budget(Duration::from_millis(3000)),
            Duration::from_millis(1500)
        );
        assert_eq!(
            pasteboard_backup_reconnect_budget(Duration::from_millis(800)),
            Duration::from_millis(400)
        );
        assert_eq!(
            pasteboard_backup_reconnect_budget(Duration::ZERO),
            Duration::ZERO
        );
    }

    #[test]
    fn coredevice_file_mode_preserves_executable_bit_and_clamps_permissions() {
        assert_eq!(coredevice_file_mode_from_unix_permissions(0o644), 0o644);
        assert_eq!(coredevice_file_mode_from_unix_permissions(0o600), 0o644);
        assert_eq!(coredevice_file_mode_from_unix_permissions(0o666), 0o644);
        assert_eq!(coredevice_file_mode_from_unix_permissions(0o000), 0o644);
        assert_eq!(coredevice_file_mode_from_unix_permissions(0o755), 0o755);
        assert_eq!(coredevice_file_mode_from_unix_permissions(0o700), 0o755);
        assert_eq!(coredevice_file_mode_from_unix_permissions(0o111), 0o755);
        assert_eq!(coredevice_file_mode_from_unix_permissions(0o4755), 0o755);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;

            let dir = tempfile::tempdir().expect("tempdir");
            let reg_path = dir.path().join("Info.plist");
            let bin_path = dir.path().join("App");
            std::fs::write(&reg_path, b"plist").expect("write regular");
            std::fs::write(&bin_path, b"macho").expect("write exec");
            std::fs::set_permissions(&reg_path, std::fs::Permissions::from_mode(0o644))
                .expect("chmod regular");
            std::fs::set_permissions(&bin_path, std::fs::Permissions::from_mode(0o755))
                .expect("chmod exec");

            let reg_meta = std::fs::metadata(&reg_path).expect("stat regular");
            let bin_meta = std::fs::metadata(&bin_path).expect("stat exec");
            assert_eq!(coredevice_file_mode_from_metadata(&reg_meta), 0o644);
            assert_eq!(coredevice_file_mode_from_metadata(&bin_meta), 0o755);
        }
    }

    #[test]
    fn coredevice_parent_dir_prefixes_walk_nested_paths_in_order() {
        assert!(coredevice_parent_dir_prefixes("file.txt").is_empty());
        assert_eq!(
            coredevice_parent_dir_prefixes("Documents/file.txt"),
            vec!["Documents"]
        );
        assert_eq!(
            coredevice_parent_dir_prefixes("Documents/Applications/foo.app/public/index.html"),
            vec![
                "Documents",
                "Documents/Applications",
                "Documents/Applications/foo.app",
                "Documents/Applications/foo.app/public",
            ]
        );
        assert_eq!(
            coredevice_parent_dir_prefixes("./a//b/c.bin"),
            vec!["a", "a/b"]
        );
    }

    #[test]
    fn coredevice_domain_mobile_ownership_mapping() {
        assert_eq!(
            coredevice_mobile_owner(FileDomain::AppDataContainer),
            Some((IOS_MOBILE_UID, IOS_MOBILE_GID))
        );
        assert_eq!(
            coredevice_mobile_owner(FileDomain::AppGroupDataContainer),
            Some((IOS_MOBILE_UID, IOS_MOBILE_GID))
        );
        assert_eq!(
            coredevice_mobile_owner(FileDomain::Temporary),
            Some((IOS_MOBILE_UID, IOS_MOBILE_GID))
        );
        assert_eq!(coredevice_mobile_owner(FileDomain::SystemCrashLogs), None);
    }

    #[test]
    fn coredevice_wire_requests_encode_expected_mode_and_attributes() {
        let mkdir = build_coredevice_create_dir_request(
            "Documents/Applications/foo.app",
            COREDEVICE_DIR_MODE,
            "sid-1",
        );
        assert!(matches!(
            mkdir.get("OperationType"),
            Some(xpc::XPCObject::String(s)) if s == "CreateDirectory"
        ));
        assert!(matches!(
            mkdir.get("Mode"),
            Some(xpc::XPCObject::UInt64(0o755))
        ));
        assert!(matches!(
            mkdir.get("Path"),
            Some(xpc::XPCObject::String(s)) if s == "Documents/Applications/foo.app"
        ));

        let open = build_coredevice_open_file_request(
            "Documents/Applications/foo.app/App",
            0x0601,
            COREDEVICE_FILE_MODE_EXECUTABLE,
            "sid-1",
        );
        assert!(matches!(
            open.get("OperationType"),
            Some(xpc::XPCObject::String(s)) if s == "OpenFile"
        ));
        assert!(matches!(
            open.get("Flags"),
            Some(xpc::XPCObject::Int64(0x0601))
        ));
        assert!(matches!(
            open.get("Mode"),
            Some(xpc::XPCObject::UInt64(0o755))
        ));

        let set_with_owner = build_coredevice_set_attributes_request(
            "Documents/Applications/foo.app/App",
            0o755,
            Some((501, 501)),
            "sid-1",
        );
        let Some(xpc::XPCObject::Data(attr_bytes)) = set_with_owner.get("Attributes") else {
            panic!("expected Attributes Data payload");
        };
        let parsed: serde_json::Value =
            serde_json::from_slice(attr_bytes).expect("valid attributes json");
        assert_eq!(parsed["permissions"], 0o755);
        assert_eq!(parsed["uid"], 501);
        assert_eq!(parsed["gid"], 501);

        let set_without_owner =
            build_coredevice_set_attributes_request("crash.ips", 0o644, None, "sid-1");
        let Some(xpc::XPCObject::Data(attr_bytes_no_owner)) = set_without_owner.get("Attributes")
        else {
            panic!("expected Attributes Data payload");
        };
        let parsed_no_owner: serde_json::Value =
            serde_json::from_slice(attr_bytes_no_owner).expect("valid attributes json");
        assert_eq!(parsed_no_owner["permissions"], 0o644);
        assert!(parsed_no_owner.get("uid").is_none());
        assert!(parsed_no_owner.get("gid").is_none());
    }

    #[test]
    fn coredevice_existing_dir_repair_only_repairs_broken_or_root_owned_dirs() {
        assert_eq!(
            coredevice_existing_dir_repair_attrs(
                br#"{"fileType":"directory","permissions":493,"uid":501,"gid":501}"#,
                true,
            ),
            None
        );
        assert_eq!(
            coredevice_existing_dir_repair_attrs(
                br#"{"fileType":"directory","permissions":448,"uid":501,"gid":501}"#,
                true,
            ),
            None
        );
        assert_eq!(
            coredevice_existing_dir_repair_attrs(
                br#"{"fileType":"directory","permissions":0,"uid":501,"gid":501}"#,
                true,
            ),
            Some(CoreDeviceRepairAttrs {
                permissions: 0o755,
                owner: Some((501, 501)),
            })
        );
        assert_eq!(
            coredevice_existing_dir_repair_attrs(
                br#"{"fileType":"directory","permissions":493,"uid":0,"gid":0}"#,
                true,
            ),
            Some(CoreDeviceRepairAttrs {
                permissions: 0o755,
                owner: Some((501, 501)),
            })
        );
        assert_eq!(
            coredevice_existing_dir_repair_attrs(
                br#"{"fileType":"directory","permissions":493,"uid":0,"gid":0}"#,
                false,
            ),
            None
        );
        assert_eq!(
            coredevice_existing_dir_repair_attrs(
                br#"{"fileType":"directory","permissions":365,"uid":501,"gid":501}"#,
                true,
            ),
            Some(CoreDeviceRepairAttrs {
                permissions: 0o755,
                owner: Some((501, 501)),
            })
        );
        assert_eq!(
            coredevice_existing_dir_repair_attrs(
                br#"{"fileType":"directory","permissions":16877,"uid":501,"gid":501}"#,
                true,
            ),
            None
        );
        assert_eq!(
            coredevice_existing_dir_repair_attrs(
                br#"{"fileType":"regular","permissions":0,"uid":0,"gid":0}"#,
                true,
            ),
            None
        );
        assert_eq!(
            coredevice_existing_dir_repair_attrs(b"not-json", true),
            None
        );
    }
}

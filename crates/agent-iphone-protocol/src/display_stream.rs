//! Live CoreDevice `DisplayService` screen-sharing negotiation, HID auth gate,
//! and zero-ffmpeg HEVC RTP → ISO-BMFF MP4 recorder.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use idevice::rsd::RsdHandshake;
use idevice::services::core_device::{
    CallInfoBlob, DisplayServiceClient, HevcDepacketizer, RtpPacket, build_screen_audio_offer,
    build_screen_video_offer, build_start_audio_parameters, build_start_video_parameters,
};
use idevice::tcp::handle::{AdapterHandle, UdpSocketHandle};
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;
use tracing::{debug, warn};

use crate::error::{ProtocolError, ProtocolResult};
use crate::motion_meter::{MotionMeter, MotionReading};
use crate::mp4::{
    DEFAULT_TIMESCALE, Mp4Writer, ParameterSets, is_keyframe_nal, nal_type, sample_from_nals,
    split_annex_b_nals,
};
use crate::verified_input::{HidWarmupPolicy, HidWarmupReceipt, wait_for_hid_warmup};

fn now_unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

const CLIENT_SUPPORTED_FEATURES: u64 = 140;

/// Environment variable that forces the HID auth gate to open full audio+video
/// (`CoreDeviceScreenSharing`) instead of the default audio-only gate.
pub const HID_VIDEO_GATE_ENV: &str = "AGENT_IPHONE_HID_VIDEO_GATE";

/// CoreDevice `DisplayService` stream negotiation mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DisplayStreamMode {
    /// Start only the `audio` media stream to open `dtuhidd`'s HID auth gate without
    /// activating video screen sharing (`UIScreen.main.isCaptured` stays `false`).
    /// Falls back to video only if CoreDevice refuses audio with error `9022`.
    AudioOnly,
    /// Start both `audio` and `video` (`CoreDeviceScreenSharing`), required for MP4
    /// recording and live HEVC mirroring.
    AudioAndVideo,
}

/// Action planned when a caller requests a live media tap (video or audio).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaTapAction {
    /// Reuse the existing recording or `HidAuthGate` stream.
    Reuse,
    /// Open a fresh `DisplayService` stream in the given mode.
    Start(DisplayStreamMode),
    /// Tear down the active audio-only `HidAuthGate` and reopen in `AudioAndVideo` mode.
    UpgradeToVideo,
}

/// Parse an optional `AGENT_IPHONE_HID_VIDEO_GATE` value into a [`DisplayStreamMode`].
///
/// Defaults to [`DisplayStreamMode::AudioOnly`] unless explicitly set to a truthy value
/// (`1`, `true`, `yes`, `on`).
pub fn hid_gate_mode_from_env_value(raw: Option<&str>) -> DisplayStreamMode {
    let truthy = raw.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    });
    if truthy {
        DisplayStreamMode::AudioAndVideo
    } else {
        DisplayStreamMode::AudioOnly
    }
}

/// Resolve the default [`DisplayStreamMode`] for `ensure_hid_gate()` from the process environment.
pub fn default_hid_gate_stream_mode() -> DisplayStreamMode {
    let val = std::env::var(HID_VIDEO_GATE_ENV).ok();
    hid_gate_mode_from_env_value(val.as_deref())
}

/// Returns `true` if a CoreDevice error string represents media-in-use conflict `9022`.
pub fn is_coredevice_error_9022(msg: &str) -> bool {
    msg.contains("9022")
}

/// Conservatively detect whether a `DisplayService::get_media_stream_server_status` response
/// positively indicates that no media stream is currently active on the device.
///
/// Unknown/unrecognized dictionary shapes return `false` so healthy streams on newer iOS builds
/// are never torn down spuriously.
pub fn display_server_status_is_inactive(val: &plist::Value) -> bool {
    let Some(dict) = val.as_dictionary() else {
        return false;
    };
    if dict.is_empty() {
        return true;
    }
    if let Some(active) = dict
        .get("isActive")
        .or_else(|| dict.get("active"))
        .and_then(plist::Value::as_boolean)
    {
        return !active;
    }
    if let Some(state) = dict.get("state").and_then(plist::Value::as_string) {
        let lower = state.trim().to_ascii_lowercase();
        if matches!(lower.as_str(), "inactive" | "stopped" | "idle" | "none") {
            return true;
        }
    }
    if let Some(cfg) = dict.get("streamConfig") {
        if let Some(cfg_dict) = cfg.as_dictionary() {
            if cfg_dict.is_empty() {
                return true;
            }
        }
    }
    false
}

/// Decide whether to reuse, start, or upgrade a `DisplayService` media tap.
pub const fn plan_media_tap_transition(
    has_recording: bool,
    existing_gate_has_video: Option<bool>,
    require_video: bool,
) -> MediaTapAction {
    if has_recording {
        return MediaTapAction::Reuse;
    }
    match (existing_gate_has_video, require_video) {
        (Some(true), _) => MediaTapAction::Reuse,
        (Some(false), false) => MediaTapAction::Reuse,
        (Some(false), true) => MediaTapAction::UpgradeToVideo,
        (None, true) => MediaTapAction::Start(DisplayStreamMode::AudioAndVideo),
        (None, false) => MediaTapAction::Start(DisplayStreamMode::AudioOnly),
    }
}

/// Packet threshold where iOS 27 `dtscreencaptured` RCTL streams can freeze if RTP packets
/// accumulate without frame progress (`4,096` packets).
pub const RCTL_FREEZE_PACKET_THRESHOLD: u64 = 4_096;

/// Default keyframe stall timeout before the stream watchdog flags a missing IDR/VPS/SPS/PPS.
pub const DEFAULT_KEYFRAME_STALL_TIMEOUT: Duration = Duration::from_secs(5);

/// Classification of HEVC display stream stalls detected by the watchdogs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamStallKind {
    /// No initial VPS/SPS/PPS + IDR keyframe arrived within the stall timeout.
    InitialKeyframeTimeout,
    /// Packets stopped progressing into frames after 4,096-packet RCTL boundary.
    RctlFreeze,
    /// Mid-stream keyframe/frame stall exceeded the watchdog timeout.
    MidStreamStall,
}

/// Detects the 4,096-packet RCTL freeze condition on iOS 27 HEVC RTP streams and triggers
/// depacketizer reset / recovery.
#[derive(Debug, Clone)]
pub struct RctlFreezeWatchdog {
    packet_threshold: u64,
    packets_since_frame: u64,
    total_packets: u64,
    last_timestamp: Option<u32>,
    identical_ts_packets: u64,
    recoveries: u32,
}

impl Default for RctlFreezeWatchdog {
    fn default() -> Self {
        Self::new(RCTL_FREEZE_PACKET_THRESHOLD)
    }
}

impl RctlFreezeWatchdog {
    pub const fn new(packet_threshold: u64) -> Self {
        Self {
            packet_threshold: if packet_threshold == 0 {
                RCTL_FREEZE_PACKET_THRESHOLD
            } else {
                packet_threshold
            },
            packets_since_frame: 0,
            total_packets: 0,
            last_timestamp: None,
            identical_ts_packets: 0,
            recoveries: 0,
        }
    }

    /// Record an incoming RTP packet timestamp. Returns `true` when an RCTL freeze is detected.
    pub fn record_packet(&mut self, rtp_timestamp: u32) -> bool {
        self.total_packets = self.total_packets.saturating_add(1);
        self.packets_since_frame = self.packets_since_frame.saturating_add(1);
        if self.last_timestamp == Some(rtp_timestamp) {
            self.identical_ts_packets = self.identical_ts_packets.saturating_add(1);
        } else {
            self.last_timestamp = Some(rtp_timestamp);
            self.identical_ts_packets = 1;
        }
        self.packets_since_frame >= self.packet_threshold
            || self.identical_ts_packets >= self.packet_threshold
    }

    /// Record that a valid HEVC frame was emitted, clearing stall counters.
    pub fn record_frame(&mut self) {
        self.packets_since_frame = 0;
        self.identical_ts_packets = 0;
    }

    /// Record a recovery reset (e.g. depacketizer flush/re-sync).
    pub fn mark_recovered(&mut self) {
        self.recoveries = self.recoveries.saturating_add(1);
        self.packets_since_frame = 0;
        self.identical_ts_packets = 0;
    }

    pub const fn recoveries(&self) -> u32 {
        self.recoveries
    }

    pub const fn total_packets(&self) -> u64 {
        self.total_packets
    }
}

/// Watchdog tracking initial and mid-stream HEVC keyframe/frame delivery.
#[derive(Debug, Clone)]
pub struct KeyframeStallWatchdog {
    started_at: Instant,
    last_frame_at: Option<Instant>,
    last_keyframe_at: Option<Instant>,
    stall_timeout: Duration,
}

impl KeyframeStallWatchdog {
    pub fn new(stall_timeout: Duration) -> Self {
        Self {
            started_at: Instant::now(),
            last_frame_at: None,
            last_keyframe_at: None,
            stall_timeout,
        }
    }

    pub fn record_frame(&mut self, is_keyframe: bool, now: Instant) {
        self.last_frame_at = Some(now);
        if is_keyframe {
            self.last_keyframe_at = Some(now);
        }
    }

    /// Check whether the stream has stalled as of `now`.
    pub fn check_stall(&self, now: Instant) -> Option<StreamStallKind> {
        if self.last_keyframe_at.is_none() {
            if now.saturating_duration_since(self.started_at) >= self.stall_timeout {
                return Some(StreamStallKind::InitialKeyframeTimeout);
            }
            return None;
        }
        if let Some(last) = self.last_frame_at {
            if now.saturating_duration_since(last) >= self.stall_timeout {
                return Some(StreamStallKind::MidStreamStall);
            }
        }
        None
    }
}

/// Returns `true` if `png_bytes` is a valid PNG whose IHDR chunk specifies 16-bit depth.
///
/// iOS 18+/27+ HDR / Display-P3 screenshots can be emitted as 16-bit PNGs, which break
/// downstream 8-bit vision/OCR pipelines unless normalized.
pub fn is_16bit_png(png_bytes: &[u8]) -> bool {
    const PNG_SIG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
    // PNG signature (8) + length (4) + "IHDR" (4) + width (4) + height (4) + bit_depth (1) = 25 bytes
    if png_bytes.len() < 25 || &png_bytes[..8] != PNG_SIG || &png_bytes[12..16] != b"IHDR" {
        return false;
    }
    png_bytes[24] == 16
}

/// Normalize a 16-bit-per-channel PNG (e.g. iOS Display-P3 HDR capture) into a standard
/// 8-bit-per-channel PNG. Non-16-bit PNGs are returned unchanged without re-encoding.
pub fn normalize_png_16bit_to_8bit(png_bytes: &[u8]) -> ProtocolResult<Vec<u8>> {
    if !is_16bit_png(png_bytes) {
        return Ok(png_bytes.to_vec());
    }
    let dyn_img = image::load_from_memory_with_format(png_bytes, image::ImageFormat::Png)
        .map_err(|e| ProtocolError::InvalidArgument(format!("failed to decode 16-bit PNG: {e}")))?;
    let mut out = std::io::Cursor::new(Vec::with_capacity(png_bytes.len() / 2));
    match dyn_img {
        image::DynamicImage::ImageLuma16(buf) => {
            let converted: image::GrayImage = image::DynamicImage::ImageLuma16(buf).to_luma8();
            converted.write_to(&mut out, image::ImageFormat::Png)
        }
        image::DynamicImage::ImageLumaA16(buf) => {
            let converted: image::GrayAlphaImage =
                image::DynamicImage::ImageLumaA16(buf).to_luma_alpha8();
            converted.write_to(&mut out, image::ImageFormat::Png)
        }
        image::DynamicImage::ImageRgb16(buf) => {
            let converted: image::RgbImage = image::DynamicImage::ImageRgb16(buf).to_rgb8();
            converted.write_to(&mut out, image::ImageFormat::Png)
        }
        image::DynamicImage::ImageRgba16(buf) => {
            let converted: image::RgbaImage = image::DynamicImage::ImageRgba16(buf).to_rgba8();
            converted.write_to(&mut out, image::ImageFormat::Png)
        }
        other => other.to_rgba8().write_to(&mut out, image::ImageFormat::Png),
    }
    .map_err(|e| ProtocolError::InvalidArgument(format!("failed to encode 8-bit PNG: {e}")))?;
    Ok(out.into_inner())
}

/// One depacketized live HEVC access unit emitted by CoreDevice `DisplayService`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LiveHevcFrame {
    pub seq: u64,
    pub rtp_timestamp: u32,
    pub is_keyframe: bool,
    pub width: Option<u16>,
    pub height: Option<u16>,
    /// Annex-B HEVC access unit bytes (`00 00 00 01` start codes; IDR frames guarantee VPS/SPS/PPS prefix).
    pub annex_b: Vec<u8>,
}

/// One live CoreDevice system audio RTP packet emitted by `DisplayService` (`audio_udp`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LiveAudioPacket {
    pub sequence_number: u16,
    pub timestamp: u32,
    pub payload_type: u8,
    pub payload: Vec<u8>,
    pub raw_rtp: Vec<u8>,
}

fn spawn_audio_tap(
    audio_udp: UdpSocketHandle,
    audio_tx: tokio::sync::broadcast::Sender<LiveAudioPacket>,
    alive: Option<Arc<AtomicBool>>,
    health: Option<Arc<std::sync::Mutex<StreamHealth>>>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        while let Ok(dg) = audio_udp.recv().await {
            if audio_tx.receiver_count() == 0 {
                continue;
            }
            if let Some(pkt) = RtpPacket::parse(&dg.data) {
                let _ = audio_tx.send(LiveAudioPacket {
                    sequence_number: pkt.sequence_number,
                    timestamp: pkt.timestamp,
                    payload_type: pkt.payload_type,
                    payload: pkt.payload.to_vec(),
                    raw_rtp: dg.data,
                });
            } else if !dg.data.is_empty() {
                let _ = audio_tx.send(LiveAudioPacket {
                    sequence_number: 0,
                    timestamp: 0,
                    payload_type: 0,
                    payload: dg.data.clone(),
                    raw_rtp: dg.data,
                });
            }
        }
        if let Some(flag) = alive {
            flag.store(false, Ordering::Release);
        }
        if let Some(h_arc) = health
            && let Ok(mut h) = h_arc.lock()
        {
            h.stream_alive = false;
        }
    })
}

fn ensure_annex_b_parameter_sets(
    nals: &[&[u8]],
    ps: Option<&ParameterSets>,
    is_key: bool,
) -> Vec<u8> {
    let mut out = Vec::new();
    let has_vps = nals
        .iter()
        .any(|n| n.len() >= 2 && nal_type(n) == crate::mp4::NAL_VPS);
    if is_key && !has_vps {
        if let Some(p) = ps {
            for param_nal in [&p.vps, &p.sps, &p.pps] {
                out.extend_from_slice(&[0, 0, 0, 1]);
                out.extend_from_slice(param_nal);
            }
        }
    }
    for nal in nals {
        if !nal.is_empty() {
            out.extend_from_slice(&[0, 0, 0, 1]);
            out.extend_from_slice(nal);
        }
    }
    out
}

/// Live DisplayService media tap & HID auth gate.
///
/// Continuously drains `audio_udp` (and optionally depacketizes `video_udp` when video is active)
/// in the background so:
/// 1. `backboardd` / `dtuhidd` accepts UniversalHID/IndigoHID events without overflowing `jktcp` buffers,
/// 2. In default audio-only mode, `UIScreen.main.isCaptured` stays `false` (avoiding screen-recording
///    overlays in apps that monitor screen capture),
/// 3. When video is active, zero-decode [`MotionMeter`] + RCTL/keyframe watchdogs stay continuously
///    updated for ~0ms `wait_stable` and live HEVC frames (`subscribe_video`) broadcast with zero
///    session-mutex contention.
pub struct HidAuthGate {
    client: DisplayServiceClient<Box<dyn idevice::ReadWrite + 'static>>,
    drain_tasks: Vec<tokio::task::JoinHandle<()>>,
    warmup_receipt: HidWarmupReceipt,
    has_video: bool,
    alive: Arc<AtomicBool>,
    last_verified_at: Instant,
    needs_reverify: bool,
    video_tx: tokio::sync::broadcast::Sender<LiveHevcFrame>,
    audio_tx: tokio::sync::broadcast::Sender<LiveAudioPacket>,
    health: Arc<std::sync::Mutex<StreamHealth>>,
    latest_keyframe: Arc<std::sync::Mutex<Option<LiveHevcFrame>>>,
}

impl HidAuthGate {
    pub async fn from_stream(stream: ScreenMediaStream) -> Self {
        Self::from_stream_with_policy(stream, HidWarmupPolicy::default()).await
    }

    pub async fn from_stream_with_policy(
        stream: ScreenMediaStream,
        policy: HidWarmupPolicy,
    ) -> Self {
        let ScreenMediaStream {
            client,
            audio_udp,
            video_udp,
        } = stream;
        let (video_tx, _) = tokio::sync::broadcast::channel(32);
        let (audio_tx, _) = tokio::sync::broadcast::channel(256);
        let alive = Arc::new(AtomicBool::new(true));
        let health = Arc::new(std::sync::Mutex::new(StreamHealth {
            stream_alive: true,
            ..StreamHealth::default()
        }));
        let latest_keyframe = Arc::new(std::sync::Mutex::new(None));

        let t_audio = spawn_audio_tap(
            audio_udp,
            audio_tx.clone(),
            Some(Arc::clone(&alive)),
            Some(Arc::clone(&health)),
        );
        let mut drain_tasks = vec![t_audio];

        let (has_video, first_rtp_rx) = if let Some(video_udp) = video_udp {
            let (first_rtp_tx, first_rtp_rx) = tokio::sync::oneshot::channel();
            let video_tx_bg = video_tx.clone();
            let alive_bg = Arc::clone(&alive);
            let health_bg = Arc::clone(&health);
            if let Ok(mut h) = health_bg.lock() {
                h.stream_alive = true;
            }
            let latest_kf_bg = Arc::clone(&latest_keyframe);
            let t_video = tokio::spawn(async move {
                let mut tx = Some(first_rtp_tx);
                let mut depacketizer = HevcDepacketizer::new();
                let mut motion_meter = MotionMeter::default();
                let mut rctl_watchdog = RctlFreezeWatchdog::default();
                let mut keyframe_watchdog =
                    KeyframeStallWatchdog::new(DEFAULT_KEYFRAME_STALL_TIMEOUT);
                let mut params: Option<ParameterSets> = None;
                let mut packets: u64 = 0;
                let mut frame_seq: u64 = 0;

                loop {
                    match tokio::time::timeout(Duration::from_millis(250), video_udp.recv()).await {
                        Ok(Ok(dg)) => {
                            if let Some(ch) = tx.take() {
                                let _ = ch.send(());
                            }
                            let Some(pkt) = RtpPacket::parse(&dg.data) else {
                                continue;
                            };
                            packets += 1;
                            if rctl_watchdog.record_packet(pkt.timestamp) {
                                depacketizer = HevcDepacketizer::new();
                                rctl_watchdog.mark_recovered();
                                if let Ok(mut h) = health_bg.lock() {
                                    h.rctl_recoveries = rctl_watchdog.recoveries();
                                    h.watchdog_warning = Some(format!(
                                        "RCTL freeze recovery triggered after {packets} RTP packets"
                                    ));
                                }
                            }
                            depacketizer.push(pkt.sequence_number, pkt.timestamp, pkt.payload);
                            let annex_b = depacketizer.take_output();
                            if annex_b.is_empty() {
                                continue;
                            }
                            let nals = split_annex_b_nals(&annex_b);
                            let _ = refresh_parameter_sets(&mut params, &nals);
                            let is_key = nals
                                .iter()
                                .any(|n| n.len() >= 2 && is_keyframe_nal(nal_type(n)));
                            let sample_len: usize = nals.iter().map(|n| n.len()).sum();
                            if sample_len == 0 {
                                continue;
                            }
                            frame_seq += 1;
                            rctl_watchdog.record_frame();
                            keyframe_watchdog.record_frame(is_key, Instant::now());
                            let motion = motion_meter.observe(sample_len, is_key);
                            if let Ok(mut h) = health_bg.lock() {
                                h.stream_alive = true;
                                h.last_frame_unix_ms = Some(now_unix_ms());
                                if is_key {
                                    h.keyframes_seen = h.keyframes_seen.saturating_add(1);
                                }
                                h.motion_settled = motion_meter.is_settled();
                                h.motion_floor_bytes = motion.floor_bytes;
                                h.last_motion = Some(motion);
                                h.rctl_recoveries = rctl_watchdog.recoveries();
                            }
                            if is_key || video_tx_bg.receiver_count() > 0 {
                                let framed =
                                    ensure_annex_b_parameter_sets(&nals, params.as_ref(), is_key);
                                let live_frame = LiveHevcFrame {
                                    seq: frame_seq,
                                    rtp_timestamp: pkt.timestamp,
                                    is_keyframe: is_key,
                                    width: params.as_ref().map(ParameterSets::width),
                                    height: params.as_ref().map(ParameterSets::height),
                                    annex_b: framed,
                                };
                                if is_key {
                                    if let Ok(mut slot) = latest_kf_bg.lock() {
                                        *slot = Some(live_frame.clone());
                                    }
                                }
                                let _ = video_tx_bg.send(live_frame);
                            }
                        }
                        Ok(Err(_)) => {
                            alive_bg.store(false, Ordering::Release);
                            if let Ok(mut h) = health_bg.lock() {
                                h.stream_alive = false;
                            }
                            break;
                        }
                        Err(_) => {
                            if let Some(stall) = keyframe_watchdog.check_stall(Instant::now()) {
                                if let Ok(mut h) = health_bg.lock() {
                                    if h.watchdog_warning.is_none() {
                                        h.watchdog_warning = Some(format!(
                                            "HEVC keyframe stall watchdog triggered: {stall:?}"
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }
            });
            drain_tasks.push(t_video);
            (true, Some(first_rtp_rx))
        } else {
            // Audio-only gate: no video RTP stream; `wait_for_hid_warmup(None, policy)` settles
            // via `fallback_settle` directly without burning `first_rtp_timeout`.
            (false, None)
        };

        let warmup_receipt = wait_for_hid_warmup(first_rtp_rx, policy).await;
        Self {
            client,
            drain_tasks,
            warmup_receipt,
            has_video,
            alive,
            last_verified_at: Instant::now(),
            needs_reverify: false,
            video_tx,
            audio_tx,
            health,
            latest_keyframe,
        }
    }

    pub const fn warmup_receipt(&self) -> HidWarmupReceipt {
        self.warmup_receipt
    }

    pub const fn has_video(&self) -> bool {
        self.has_video
    }

    pub const fn is_audio_only(&self) -> bool {
        !self.has_video
    }

    /// Returns `true` while the local UDP drain task(s) are still running and have not exited.
    pub fn is_alive(&self) -> bool {
        self.alive.load(Ordering::Acquire) && self.drain_tasks.iter().all(|t| !t.is_finished())
    }

    /// Flag this gate for a server-side `DisplayService` status probe before the next HID input
    /// (e.g. after launching an app that may interrupt audio/camera sessions on iOS).
    pub fn mark_needs_reverify(&mut self) {
        self.needs_reverify = true;
    }

    /// Returns `true` if the gate should be probed against `DisplayService` before trusting it.
    pub fn should_reverify(&self, interval: Duration) -> bool {
        self.needs_reverify || self.last_verified_at.elapsed() >= interval
    }

    /// Probe the live `DisplayService` control channel to verify the device did not tear down
    /// the media stream (e.g. due to Face ID, StoreKit, Camera, or AVAudioSession interruption).
    ///
    /// Returns `false` when the gate is confirmed dead/inactive and must be reopened.
    pub async fn check_server_stream_alive(&mut self, timeout: Duration) -> bool {
        if !self.is_alive() {
            return false;
        }
        match tokio::time::timeout(timeout, self.client.get_media_stream_server_status()).await {
            Ok(Ok(val)) => {
                self.last_verified_at = Instant::now();
                self.needs_reverify = false;
                if display_server_status_is_inactive(&val) {
                    warn!(
                        "DisplayService server reports inactive media stream; HID auth gate must be reopened"
                    );
                    self.alive.store(false, Ordering::Release);
                    if let Ok(mut h) = self.health.lock() {
                        h.stream_alive = false;
                    }
                    return false;
                }
                true
            }
            Ok(Err(err)) => {
                let msg = err.to_string().to_ascii_lowercase();
                if msg.contains("unimplemented") || msg.contains("unsupported") {
                    self.last_verified_at = Instant::now();
                    self.needs_reverify = false;
                    return true;
                }
                warn!(
                    "DisplayService HID auth gate status probe failed ({err}); marking gate stale"
                );
                self.alive.store(false, Ordering::Release);
                if let Ok(mut h) = self.health.lock() {
                    h.stream_alive = false;
                }
                false
            }
            Err(_) => {
                // Transient Wi-Fi jitter on status probe: keep existing gate rather than thrashing,
                // but refresh timestamp so back-to-back taps don't stall repeatedly.
                self.last_verified_at = Instant::now();
                self.needs_reverify = false;
                true
            }
        }
    }

    pub fn stream_health(&self) -> StreamHealth {
        self.health.lock().map(|g| g.clone()).unwrap_or_default()
    }

    pub fn subscribe_video(
        &self,
    ) -> (
        Option<LiveHevcFrame>,
        tokio::sync::broadcast::Receiver<LiveHevcFrame>,
    ) {
        let kf = self.latest_keyframe.lock().ok().and_then(|g| g.clone());
        (kf, self.video_tx.subscribe())
    }

    pub fn subscribe_audio(&self) -> tokio::sync::broadcast::Receiver<LiveAudioPacket> {
        self.audio_tx.subscribe()
    }

    pub async fn stop(mut self) {
        for t in self.drain_tasks.drain(..) {
            t.abort();
        }
        let _ = tokio::time::timeout(Duration::from_secs(5), self.client.stop_media_stream()).await;
    }
}

impl Drop for HidAuthGate {
    fn drop(&mut self) {
        for t in self.drain_tasks.drain(..) {
            t.abort();
        }
    }
}

/// Active DisplayService screen-sharing stream & UDP sockets bound on the tunnel.
pub struct ScreenMediaStream {
    pub client: DisplayServiceClient<Box<dyn idevice::ReadWrite + 'static>>,
    pub audio_udp: UdpSocketHandle,
    pub video_udp: Option<UdpSocketHandle>,
}

impl ScreenMediaStream {
    pub fn has_video(&self) -> bool {
        self.video_udp.is_some()
    }

    pub fn is_audio_only(&self) -> bool {
        self.video_udp.is_none()
    }

    pub async fn stop(mut self) {
        let _ = tokio::time::timeout(Duration::from_secs(5), self.client.stop_media_stream()).await;
    }
}

/// Default timeout for establishing a CoreDevice `DisplayService` media stream.
pub const DEFAULT_DISPLAY_STREAM_TIMEOUT: Duration = Duration::from_secs(15);

/// Start an audio + video CoreDevice screen-sharing session over `adapter` + `handshake`.
///
/// Mirrors Xcode Device Hub: starts audio first on `client_session_id`, then video on the
/// same session. Also opens `dtuhidd`'s authentication gate required for UniversalHID touch.
pub async fn start_screen_media_stream(
    adapter: &mut AdapterHandle,
    handshake: &mut RsdHandshake,
    display_id: i64,
) -> ProtocolResult<ScreenMediaStream> {
    start_screen_media_stream_with_timeout(
        adapter,
        handshake,
        display_id,
        DEFAULT_DISPLAY_STREAM_TIMEOUT,
    )
    .await
}

/// Start an audio + video CoreDevice `DisplayService` screen-sharing session with an explicit
/// I/O timeout.
pub async fn start_screen_media_stream_with_timeout(
    adapter: &mut AdapterHandle,
    handshake: &mut RsdHandshake,
    display_id: i64,
    timeout: Duration,
) -> ProtocolResult<ScreenMediaStream> {
    start_screen_media_stream_with_mode(
        adapter,
        handshake,
        display_id,
        timeout,
        DisplayStreamMode::AudioAndVideo,
    )
    .await
}

/// Start a CoreDevice `DisplayService` media stream in an explicit [`DisplayStreamMode`]
/// (`AudioOnly` or `AudioAndVideo`) with an explicit I/O timeout.
///
/// In [`DisplayStreamMode::AudioOnly`], only the `audio` media stream is started so iOS keeps
/// `UIScreen.main.isCaptured == false`; video is started only as a fallback if CoreDevice refuses
/// audio with error `9022`.
pub async fn start_screen_media_stream_with_mode(
    adapter: &mut AdapterHandle,
    handshake: &mut RsdHandshake,
    display_id: i64,
    timeout: Duration,
    mode: DisplayStreamMode,
) -> ProtocolResult<ScreenMediaStream> {
    tokio::time::timeout(
        timeout,
        start_screen_media_stream_inner(adapter, handshake, display_id, mode),
    )
    .await
    .map_err(|_| {
        ProtocolError::Timeout(format!(
            "start_screen_media_stream timed out after {:.1}s",
            timeout.as_secs_f64()
        ))
    })?
}

trait MediaStreamNegotiator {
    type VideoHandle;
    async fn start_audio(&mut self) -> ProtocolResult<()>;
    async fn start_video(&mut self) -> ProtocolResult<Self::VideoHandle>;
    async fn stop_on_error(&mut self);
}

async fn negotiate_media_stream<N: MediaStreamNegotiator>(
    mode: DisplayStreamMode,
    negotiator: &mut N,
) -> ProtocolResult<Option<N::VideoHandle>> {
    match mode {
        DisplayStreamMode::AudioOnly => match negotiator.start_audio().await {
            Ok(()) => Ok(None),
            Err(audio_err) if is_coredevice_error_9022(&audio_err.to_string()) => {
                debug!(
                    "Audio-only DisplayService gate refused with CoreDevice error 9022; falling back to video stream"
                );
                let video = negotiator.start_video().await?;
                Ok(Some(video))
            }
            Err(audio_err) => Err(audio_err),
        },
        DisplayStreamMode::AudioAndVideo => {
            negotiator.start_audio().await?;
            match negotiator.start_video().await {
                Ok(video) => Ok(Some(video)),
                Err(video_err) => {
                    negotiator.stop_on_error().await;
                    Err(video_err)
                }
            }
        }
    }
}

struct LiveDisplayNegotiator<'a> {
    svc_name: &'static str,
    adapter: &'a mut AdapterHandle,
    client: &'a mut DisplayServiceClient<Box<dyn idevice::ReadWrite + 'static>>,
    display_id: i64,
    receiver_ip: String,
    sender_ip: String,
    audio_port: u16,
    call_info: CallInfoBlob,
    client_session_id: uuid::Uuid,
}

impl MediaStreamNegotiator for LiveDisplayNegotiator<'_> {
    type VideoHandle = UdpSocketHandle;

    async fn start_audio(&mut self) -> ProtocolResult<()> {
        let audio_call_id = uuid::Uuid::new_v4().to_string().to_uppercase();
        let audio_offer =
            build_screen_audio_offer(&audio_call_id, &self.call_info).map_err(|e| {
                ProtocolError::Service {
                    service: self.svc_name.into(),
                    message: format!("build_screen_audio_offer failed: {e}"),
                }
            })?;
        let audio_params = build_start_audio_parameters(
            &self.receiver_ip,
            self.audio_port,
            &self.sender_ip,
            50000,
            audio_offer,
            CLIENT_SUPPORTED_FEATURES,
            self.client_session_id,
        );
        self.client.start_media_stream(audio_params).await?;
        Ok(())
    }

    async fn start_video(&mut self) -> ProtocolResult<Self::VideoHandle> {
        let video_udp = self
            .adapter
            .bind_udp(0)
            .await
            .map_err(|e| ProtocolError::Connection(format!("bind_udp(video) failed: {e}")))?;
        let video_port = video_udp.local_port();
        let video_call_id = uuid::Uuid::new_v4().to_string().to_uppercase();
        let our_ssrc = uuid::Uuid::new_v4().as_u128() as u32;
        let video_offer = build_screen_video_offer(&video_call_id, &self.call_info, our_ssrc)
            .map_err(|e| ProtocolError::Service {
                service: self.svc_name.into(),
                message: format!("build_screen_video_offer failed: {e}"),
            })?;
        let video_params = build_start_video_parameters(
            &self.receiver_ip,
            video_port,
            &self.sender_ip,
            50001,
            video_offer,
            CLIENT_SUPPORTED_FEATURES,
            self.display_id,
            self.client_session_id,
        );
        self.client.start_media_stream(video_params).await?;
        Ok(video_udp)
    }

    async fn stop_on_error(&mut self) {
        let _ = tokio::time::timeout(Duration::from_secs(3), self.client.stop_media_stream()).await;
    }
}

async fn start_screen_media_stream_inner(
    adapter: &mut AdapterHandle,
    handshake: &mut RsdHandshake,
    display_id: i64,
    mode: DisplayStreamMode,
) -> ProtocolResult<ScreenMediaStream> {
    let svc_name = "com.apple.coredevice.displayservice";
    let port = handshake
        .services
        .get(svc_name)
        .ok_or_else(|| ProtocolError::Service {
            service: svc_name.to_string(),
            message: "displayservice not advertised in RSD handshake".to_string(),
        })?
        .port;
    let stream = adapter.connect(port).await?;
    let mut client = DisplayServiceClient::new(
        idevice::services::core_device::CoreDeviceServiceClient::new(
            Box::new(stream) as Box<dyn idevice::ReadWrite + 'static>
        )
        .await?,
    );

    let audio_udp = adapter
        .bind_udp(0)
        .await
        .map_err(|e| ProtocolError::Connection(format!("bind_udp(audio) failed: {e}")))?;

    let receiver_ip = adapter.host_ip().to_string();
    let sender_ip = adapter.peer_ip().to_string();
    let audio_port = audio_udp.local_port();

    let call_info = CallInfoBlob {
        call_id: 0,
        client_version: 1,
        device_type: "Mac17,7".into(),
        framework_version: "2205.3.1".into(),
        os_version: "25F71".into(),
        device_name: None,
        audio_device_uid: None,
    };
    let client_session_id = uuid::Uuid::new_v4();

    let mut negotiator = LiveDisplayNegotiator {
        svc_name,
        adapter,
        client: &mut client,
        display_id,
        receiver_ip,
        sender_ip,
        audio_port,
        call_info,
        client_session_id,
    };
    let video_udp = negotiate_media_stream(mode, &mut negotiator).await?;

    Ok(ScreenMediaStream {
        client,
        audio_udp,
        video_udp,
    })
}

/// Recording status / completion summary returned by `ScreenRecorder`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecordingStatus {
    pub recording: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_path: Option<PathBuf>,
    pub frames: usize,
    pub keyframes: usize,
    pub rtp_packets: u64,
    pub bytes_written: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub width: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Live HEVC stream health, zero-decode [`MotionMeter`], and RCTL/keyframe watchdog telemetry.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StreamHealth {
    #[serde(default)]
    pub stream_alive: bool,
    #[serde(default)]
    pub keyframes_seen: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_frame_unix_ms: Option<u64>,
    pub motion_settled: bool,
    pub motion_floor_bytes: usize,
    pub rctl_recoveries: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_motion: Option<MotionReading>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub watchdog_warning: Option<String>,
}

/// Sanitize an optional recording duration limit, ignoring non-positive,
/// `NaN`, or infinite values so `Duration::from_secs_f64` can never panic.
fn sanitize_max_recording_duration(max_seconds: Option<f64>) -> Option<Duration> {
    max_seconds
        .filter(|v| v.is_finite() && *v > 0.0)
        .map(Duration::from_secs_f64)
}

/// Update `params` whenever an access unit carries a complete HEVC VPS/SPS/PPS
/// triplet (for example, on initial IDR or after a portrait <-> landscape
/// rotation mid-stream). Returns `true` when `params` was populated or changed.
fn refresh_parameter_sets(params: &mut Option<ParameterSets>, nals: &[&[u8]]) -> bool {
    let Some(ps) = ParameterSets::from_nals(nals.iter().copied()) else {
        return false;
    };
    let changed = params.as_ref() != Some(&ps);
    if changed {
        *params = Some(ps);
    }
    changed
}

/// Active background HEVC RTP → ISO-BMFF MP4 recording handle.
pub struct ActiveRecording {
    stop_flag: Arc<AtomicBool>,
    status: Arc<Mutex<RecordingStatus>>,
    health: Arc<Mutex<StreamHealth>>,
    video_tx: tokio::sync::broadcast::Sender<LiveHevcFrame>,
    audio_tx: tokio::sync::broadcast::Sender<LiveAudioPacket>,
    latest_keyframe: Arc<std::sync::Mutex<Option<LiveHevcFrame>>>,
    audio_task: Option<tokio::task::JoinHandle<()>>,
    task: Option<tokio::task::JoinHandle<()>>,
}

impl ActiveRecording {
    /// Start receiving HEVC RTP from `media` and muxing directly into `output_path` (.mp4).
    pub fn start(
        media: ScreenMediaStream,
        output_path: PathBuf,
        rotation: u16,
        max_seconds: Option<f64>,
    ) -> Self {
        let ScreenMediaStream {
            mut client,
            audio_udp,
            video_udp,
        } = media;
        let stop_flag = Arc::new(AtomicBool::new(false));
        let status = Arc::new(Mutex::new(RecordingStatus {
            recording: true,
            output_path: Some(output_path.clone()),
            frames: 0,
            keyframes: 0,
            rtp_packets: 0,
            bytes_written: 0,
            width: None,
            height: None,
            error: None,
        }));
        let health = Arc::new(Mutex::new(StreamHealth::default()));
        let (video_tx, _) = tokio::sync::broadcast::channel(32);
        let (audio_tx, _) = tokio::sync::broadcast::channel(256);
        let latest_keyframe = Arc::new(std::sync::Mutex::new(None));
        let audio_task = spawn_audio_tap(audio_udp, audio_tx.clone(), None, None);

        let stop_bg = Arc::clone(&stop_flag);
        let status_bg = Arc::clone(&status);
        let health_bg = Arc::clone(&health);
        let video_tx_bg = video_tx.clone();
        let latest_kf_bg = Arc::clone(&latest_keyframe);

        let task = tokio::spawn(async move {
            let Some(video_udp) = video_udp else {
                let mut st = status_bg.lock().await;
                st.recording = false;
                st.error =
                    Some("cannot record screen from an audio-only DisplayService stream".into());
                let _ =
                    tokio::time::timeout(Duration::from_secs(5), client.stop_media_stream()).await;
                return;
            };
            let started = Instant::now();
            let max_dur = sanitize_max_recording_duration(max_seconds);
            let mut depacketizer = HevcDepacketizer::new();
            let mut motion_meter = MotionMeter::default();
            let mut rctl_watchdog = RctlFreezeWatchdog::default();
            let mut keyframe_watchdog = KeyframeStallWatchdog::new(DEFAULT_KEYFRAME_STALL_TIMEOUT);
            let mut params: Option<ParameterSets> = None;
            let mut writer = match Mp4Writer::create(&output_path) {
                Ok(w) => w,
                Err(err) => {
                    let mut st = status_bg.lock().await;
                    st.recording = false;
                    st.error = Some(err.to_string());
                    let _ =
                        tokio::time::timeout(Duration::from_secs(5), client.stop_media_stream())
                            .await;
                    return;
                }
            };
            let mut last_ts: Option<u32> = None;
            let mut packets: u64 = 0;

            while !stop_bg.load(Ordering::SeqCst) {
                if let Some(limit) = max_dur {
                    if started.elapsed() >= limit {
                        break;
                    }
                }
                match tokio::time::timeout(Duration::from_millis(250), video_udp.recv()).await {
                    Ok(Ok(dg)) => {
                        let Some(pkt) = RtpPacket::parse(&dg.data) else {
                            continue;
                        };
                        packets += 1;
                        if rctl_watchdog.record_packet(pkt.timestamp) {
                            warn!(
                                "HEVC RCTL freeze detected at {packets} packets; resetting depacketizer"
                            );
                            depacketizer = HevcDepacketizer::new();
                            rctl_watchdog.mark_recovered();
                            let mut h = health_bg.lock().await;
                            h.rctl_recoveries = rctl_watchdog.recoveries();
                            h.watchdog_warning = Some(format!(
                                "RCTL freeze recovery triggered after {packets} RTP packets"
                            ));
                        }
                        depacketizer.push(pkt.sequence_number, pkt.timestamp, pkt.payload);
                        let annex_b = depacketizer.take_output();
                        if annex_b.is_empty() {
                            continue;
                        }
                        let nals = split_annex_b_nals(&annex_b);
                        if refresh_parameter_sets(&mut params, &nals) {
                            if let Some(ref ps) = params {
                                let mut st = status_bg.lock().await;
                                st.width = Some(ps.width());
                                st.height = Some(ps.height());
                            }
                        }
                        if params.is_none() {
                            continue;
                        }
                        let is_key = nals
                            .iter()
                            .any(|n| n.len() >= 2 && is_keyframe_nal(nal_type(n)));
                        let sample = sample_from_nals(nals.iter().copied());
                        if sample.is_empty() {
                            continue;
                        }
                        rctl_watchdog.record_frame();
                        keyframe_watchdog.record_frame(is_key, Instant::now());
                        let motion: MotionReading = motion_meter.observe(sample.len(), is_key);
                        if let Some(prev_ts) = last_ts {
                            let delta = pkt.timestamp.wrapping_sub(prev_ts).max(1);
                            writer.set_last_duration(delta);
                        }
                        if let Err(err) = writer.append(&sample, is_key) {
                            warn!("MP4 append failed: {err}");
                            break;
                        }
                        last_ts = Some(pkt.timestamp);
                        let cur_frames = writer.frames();
                        let mut st = status_bg.lock().await;
                        st.frames = cur_frames;
                        st.keyframes = writer.keyframes();
                        st.rtp_packets = packets;
                        drop(st);
                        let mut h = health_bg.lock().await;
                        h.stream_alive = true;
                        h.last_frame_unix_ms = Some(now_unix_ms());
                        if is_key {
                            h.keyframes_seen = h.keyframes_seen.saturating_add(1);
                        }
                        h.motion_settled = motion_meter.is_settled();
                        h.motion_floor_bytes = motion.floor_bytes;
                        h.last_motion = Some(motion);
                        h.rctl_recoveries = rctl_watchdog.recoveries();
                        drop(h);
                        if is_key || video_tx_bg.receiver_count() > 0 {
                            let framed =
                                ensure_annex_b_parameter_sets(&nals, params.as_ref(), is_key);
                            let live_frame = LiveHevcFrame {
                                seq: cur_frames as u64,
                                rtp_timestamp: pkt.timestamp,
                                is_keyframe: is_key,
                                width: params.as_ref().map(ParameterSets::width),
                                height: params.as_ref().map(ParameterSets::height),
                                annex_b: framed,
                            };
                            if is_key {
                                if let Ok(mut slot) = latest_kf_bg.lock() {
                                    *slot = Some(live_frame.clone());
                                }
                            }
                            let _ = video_tx_bg.send(live_frame);
                        }
                    }
                    Ok(Err(err)) => {
                        debug!("video UDP recv ended: {err}");
                        health_bg.lock().await.stream_alive = false;
                        break;
                    }
                    Err(_) => {
                        // Poll timeout — check keyframe stall watchdog
                        if let Some(stall) = keyframe_watchdog.check_stall(Instant::now()) {
                            let mut h = health_bg.lock().await;
                            if h.watchdog_warning.is_none() {
                                h.watchdog_warning = Some(format!(
                                    "HEVC keyframe stall watchdog triggered: {stall:?}"
                                ));
                            }
                        }
                    }
                }
            }

            let frames = writer.frames();
            let keyframes = writer.keyframes();
            let finalize_res = if let Some(ref ps) = params {
                if frames > 0 {
                    writer.set_last_duration(DEFAULT_TIMESCALE / 30);
                    writer.finish(ps, rotation, None)
                } else {
                    writer.discard();
                    Err(ProtocolError::Mp4("no video frames captured".into()))
                }
            } else {
                writer.discard();
                Err(ProtocolError::Mp4(
                    "no HEVC VPS/SPS/PPS parameter sets received".into(),
                ))
            };

            let _ = tokio::time::timeout(Duration::from_secs(5), client.stop_media_stream()).await;

            let mut st = status_bg.lock().await;
            st.recording = false;
            st.frames = frames;
            st.keyframes = keyframes;
            st.rtp_packets = packets;
            match finalize_res {
                Ok(bytes) => st.bytes_written = bytes,
                Err(err) => st.error = Some(err.to_string()),
            }
        });

        Self {
            stop_flag,
            status,
            health,
            video_tx,
            audio_tx,
            latest_keyframe,
            audio_task: Some(audio_task),
            task: Some(task),
        }
    }

    pub async fn status(&self) -> RecordingStatus {
        self.status.lock().await.clone()
    }

    pub async fn stream_health(&self) -> StreamHealth {
        self.health.lock().await.clone()
    }

    pub async fn motion_reading(&self) -> Option<MotionReading> {
        self.health.lock().await.last_motion
    }

    pub fn subscribe_video(
        &self,
    ) -> (
        Option<LiveHevcFrame>,
        tokio::sync::broadcast::Receiver<LiveHevcFrame>,
    ) {
        let kf = self.latest_keyframe.lock().ok().and_then(|g| g.clone());
        (kf, self.video_tx.subscribe())
    }

    pub fn subscribe_audio(&self) -> tokio::sync::broadcast::Receiver<LiveAudioPacket> {
        self.audio_tx.subscribe()
    }

    pub async fn stop(mut self) -> RecordingStatus {
        self.stop_flag.store(true, Ordering::SeqCst);
        if let Some(audio_task) = self.audio_task.take() {
            audio_task.abort();
        }
        if let Some(task) = self.task.take() {
            let abort_handle = task.abort_handle();
            if tokio::time::timeout(Duration::from_secs(6), task)
                .await
                .is_err()
            {
                abort_handle.abort();
            }
        }
        self.status.lock().await.clone()
    }
}

impl Drop for ActiveRecording {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        if let Some(audio_task) = self.audio_task.take() {
            audio_task.abort();
        }
        if let Some(task) = self.task.take() {
            task.abort();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rctl_freeze_watchdog_triggers_at_4096_packets_and_recovers() {
        let mut wd = RctlFreezeWatchdog::default();
        for i in 0..4095 {
            assert!(!wd.record_packet(i));
        }
        assert!(wd.record_packet(4095));
        wd.mark_recovered();
        assert_eq!(wd.recoveries(), 1);
        assert!(!wd.record_packet(4096));
    }

    #[test]
    fn keyframe_stall_watchdog_detects_initial_and_midstream_stalls() {
        let mut wd = KeyframeStallWatchdog::new(Duration::from_secs(5));
        let start = wd.started_at;
        assert_eq!(wd.check_stall(start + Duration::from_secs(2)), None);
        assert_eq!(
            wd.check_stall(start + Duration::from_secs(6)),
            Some(StreamStallKind::InitialKeyframeTimeout)
        );
        wd.record_frame(true, start + Duration::from_secs(6));
        assert_eq!(wd.check_stall(start + Duration::from_secs(8)), None);
        assert_eq!(
            wd.check_stall(start + Duration::from_secs(12)),
            Some(StreamStallKind::MidStreamStall)
        );
    }

    #[test]
    fn normalizes_16bit_png_to_8bit_and_preserves_8bit_png() {
        // Create a 2x2 16-bit RGBA PNG.
        let img16: image::ImageBuffer<image::Rgba<u16>, Vec<u16>> =
            image::ImageBuffer::from_pixel(2, 2, image::Rgba([0xFFFF, 0x8000, 0x0000, 0xFFFF]));
        let mut png16 = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgba16(img16)
            .write_to(&mut png16, image::ImageFormat::Png)
            .unwrap();
        let bytes16 = png16.into_inner();
        assert!(is_16bit_png(&bytes16));

        let normalized = normalize_png_16bit_to_8bit(&bytes16).unwrap();
        assert!(!is_16bit_png(&normalized));
        let decoded = image::load_from_memory(&normalized).unwrap();
        assert_eq!(decoded.width(), 2);
        assert_eq!(decoded.height(), 2);

        // 8-bit PNG passes through byte-for-byte unchanged.
        let passthrough = normalize_png_16bit_to_8bit(&normalized).unwrap();
        assert_eq!(passthrough, normalized);
    }

    #[test]
    fn hid_gate_mode_defaults_to_audio_only_and_honors_env_override() {
        assert_eq!(
            hid_gate_mode_from_env_value(None),
            DisplayStreamMode::AudioOnly
        );
        assert_eq!(
            hid_gate_mode_from_env_value(Some("")),
            DisplayStreamMode::AudioOnly
        );
        assert_eq!(
            hid_gate_mode_from_env_value(Some("0")),
            DisplayStreamMode::AudioOnly
        );
        assert_eq!(
            hid_gate_mode_from_env_value(Some("false")),
            DisplayStreamMode::AudioOnly
        );
        assert_eq!(
            hid_gate_mode_from_env_value(Some("1")),
            DisplayStreamMode::AudioAndVideo
        );
        assert_eq!(
            hid_gate_mode_from_env_value(Some("TRUE")),
            DisplayStreamMode::AudioAndVideo
        );
        assert_eq!(
            hid_gate_mode_from_env_value(Some("yes")),
            DisplayStreamMode::AudioAndVideo
        );
        assert_eq!(
            hid_gate_mode_from_env_value(Some("on")),
            DisplayStreamMode::AudioAndVideo
        );
    }

    #[test]
    fn media_tap_transition_upgrades_audio_only_gate_for_video_and_preserves_video_for_audio() {
        // Nothing active: audio tap starts audio-only, video tap starts audio+video.
        assert_eq!(
            plan_media_tap_transition(false, None, false),
            MediaTapAction::Start(DisplayStreamMode::AudioOnly)
        );
        assert_eq!(
            plan_media_tap_transition(false, None, true),
            MediaTapAction::Start(DisplayStreamMode::AudioAndVideo)
        );
        // Audio-only gate active: audio tap reuses; video tap (mirror) upgrades to AudioAndVideo.
        assert_eq!(
            plan_media_tap_transition(false, Some(false), false),
            MediaTapAction::Reuse
        );
        assert_eq!(
            plan_media_tap_transition(false, Some(false), true),
            MediaTapAction::UpgradeToVideo
        );
        // Video gate active: both audio and video taps reuse without tearing down video.
        assert_eq!(
            plan_media_tap_transition(false, Some(true), false),
            MediaTapAction::Reuse
        );
        assert_eq!(
            plan_media_tap_transition(false, Some(true), true),
            MediaTapAction::Reuse
        );
        // Active recording already has audio+video: always reuse.
        assert_eq!(
            plan_media_tap_transition(true, None, false),
            MediaTapAction::Reuse
        );
        assert_eq!(
            plan_media_tap_transition(true, None, true),
            MediaTapAction::Reuse
        );
    }

    struct MockNegotiator {
        audio_res: Option<ProtocolResult<()>>,
        video_res: Option<ProtocolResult<&'static str>>,
        audio_calls: usize,
        video_calls: usize,
        stop_calls: usize,
    }

    impl MediaStreamNegotiator for MockNegotiator {
        type VideoHandle = &'static str;

        async fn start_audio(&mut self) -> ProtocolResult<()> {
            self.audio_calls += 1;
            self.audio_res.take().unwrap_or(Ok(()))
        }

        async fn start_video(&mut self) -> ProtocolResult<Self::VideoHandle> {
            self.video_calls += 1;
            self.video_res.take().unwrap_or(Ok("video-handle"))
        }

        async fn stop_on_error(&mut self) {
            self.stop_calls += 1;
        }
    }

    #[tokio::test]
    async fn audio_only_negotiation_skips_video_and_falls_back_only_on_9022() {
        // 1. Default AudioOnly succeeds: video is NEVER started (UIScreen.isCaptured stays false).
        let mut neg = MockNegotiator {
            audio_res: Some(Ok(())),
            video_res: Some(Ok("video")),
            audio_calls: 0,
            video_calls: 0,
            stop_calls: 0,
        };
        let video = negotiate_media_stream(DisplayStreamMode::AudioOnly, &mut neg)
            .await
            .unwrap();
        assert_eq!(video, None);
        assert_eq!(neg.audio_calls, 1);
        assert_eq!(neg.video_calls, 0);
        assert_eq!(neg.stop_calls, 0);

        // 2. AudioOnly refused with CoreDevice error 9022: falls back to starting video.
        let mut neg9022 = MockNegotiator {
            audio_res: Some(Err(ProtocolError::Service {
                service: "displayservice".into(),
                message: "CoreDevice error 9022: media in use".into(),
            })),
            video_res: Some(Ok("fallback-video")),
            audio_calls: 0,
            video_calls: 0,
            stop_calls: 0,
        };
        let video = negotiate_media_stream(DisplayStreamMode::AudioOnly, &mut neg9022)
            .await
            .unwrap();
        assert_eq!(video, Some("fallback-video"));
        assert_eq!(neg9022.audio_calls, 1);
        assert_eq!(neg9022.video_calls, 1);

        // 3. AudioOnly fails with non-9022 error (e.g., 9021): does NOT fall back to video.
        let mut neg9021 = MockNegotiator {
            audio_res: Some(Err(ProtocolError::Service {
                service: "displayservice".into(),
                message: "CoreDevice error 9021: unsupported iOS".into(),
            })),
            video_res: Some(Ok("should-not-run")),
            audio_calls: 0,
            video_calls: 0,
            stop_calls: 0,
        };
        let err = negotiate_media_stream(DisplayStreamMode::AudioOnly, &mut neg9021)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("9021"));
        assert_eq!(neg9021.audio_calls, 1);
        assert_eq!(neg9021.video_calls, 0);

        // 4. Explicit AudioAndVideo (record/mirror) starts both audio and video.
        let mut neg_full = MockNegotiator {
            audio_res: Some(Ok(())),
            video_res: Some(Ok("full-video")),
            audio_calls: 0,
            video_calls: 0,
            stop_calls: 0,
        };
        let video = negotiate_media_stream(DisplayStreamMode::AudioAndVideo, &mut neg_full)
            .await
            .unwrap();
        assert_eq!(video, Some("full-video"));
        assert_eq!(neg_full.audio_calls, 1);
        assert_eq!(neg_full.video_calls, 1);
        assert_eq!(neg_full.stop_calls, 0);

        // 5. AudioAndVideo video failure triggers cleanup stop_media_stream.
        let mut neg_err = MockNegotiator {
            audio_res: Some(Ok(())),
            video_res: Some(Err(ProtocolError::Service {
                service: "displayservice".into(),
                message: "video failed".into(),
            })),
            audio_calls: 0,
            video_calls: 0,
            stop_calls: 0,
        };
        assert!(
            negotiate_media_stream(DisplayStreamMode::AudioAndVideo, &mut neg_err)
                .await
                .is_err()
        );
        assert_eq!(neg_err.audio_calls, 1);
        assert_eq!(neg_err.video_calls, 1);
        assert_eq!(neg_err.stop_calls, 1);
    }

    #[test]
    fn display_server_status_inactive_detection_is_conservative_and_accurate() {
        // Empty dictionary or empty streamConfig -> inactive
        assert!(display_server_status_is_inactive(
            &plist::Value::Dictionary(plist::Dictionary::new())
        ));

        let mut empty_cfg = plist::Dictionary::new();
        empty_cfg.insert(
            "streamConfig".into(),
            plist::Value::Dictionary(plist::Dictionary::new()),
        );
        assert!(display_server_status_is_inactive(
            &plist::Value::Dictionary(empty_cfg)
        ));

        let mut active_false = plist::Dictionary::new();
        active_false.insert("isActive".into(), plist::Value::Boolean(false));
        assert!(display_server_status_is_inactive(
            &plist::Value::Dictionary(active_false)
        ));

        let mut stopped = plist::Dictionary::new();
        stopped.insert("state".into(), plist::Value::String("stopped".into()));
        assert!(display_server_status_is_inactive(
            &plist::Value::Dictionary(stopped)
        ));

        // Populated streamConfig -> active (not inactive)
        let mut inner = plist::Dictionary::new();
        inner.insert("audio".into(), plist::Value::Boolean(true));
        let mut live = plist::Dictionary::new();
        live.insert("streamConfig".into(), plist::Value::Dictionary(inner));
        assert!(!display_server_status_is_inactive(
            &plist::Value::Dictionary(live)
        ));

        // Unknown non-empty schema -> conservative false (do not spuriously kill)
        let mut unknown = plist::Dictionary::new();
        unknown.insert("serverVersion".into(), plist::Value::Integer(2.into()));
        assert!(!display_server_status_is_inactive(
            &plist::Value::Dictionary(unknown)
        ));
    }

    fn build_test_hevc_sps(width: u32, height: u32) -> Vec<u8> {
        struct BitWriter {
            bytes: Vec<u8>,
            cur: u8,
            bits: u8,
        }
        impl BitWriter {
            fn push_bit(&mut self, b: u8) {
                self.cur = (self.cur << 1) | (b & 1);
                self.bits += 1;
                if self.bits == 8 {
                    self.bytes.push(self.cur);
                    self.cur = 0;
                    self.bits = 0;
                }
            }
            fn push_bits(&mut self, val: u64, n: usize) {
                for i in (0..n).rev() {
                    self.push_bit(((val >> i) & 1) as u8);
                }
            }
            fn push_ue(&mut self, val: u32) {
                let code_num = u64::from(val) + 1;
                let len = 64 - code_num.leading_zeros() as usize;
                for _ in 0..(len - 1) {
                    self.push_bit(0);
                }
                self.push_bits(code_num, len);
            }
            fn finish(mut self) -> Vec<u8> {
                if self.bits > 0 {
                    self.cur <<= 8 - self.bits;
                    self.bytes.push(self.cur);
                }
                self.bytes
            }
        }
        let mut bw = BitWriter {
            bytes: Vec::new(),
            cur: 0,
            bits: 0,
        };
        bw.push_bits(0, 4); // vps_id
        bw.push_bits(0, 3); // max_sub_layers_minus1
        bw.push_bit(1); // temporal_id_nesting
        bw.push_bits(0, 2); // profile_space
        bw.push_bit(0); // tier_flag
        bw.push_bits(1, 5); // profile_idc = Main
        bw.push_bits(0x6000_0000, 32); // compat
        bw.push_bits(0xB000_0000_0000, 48); // constraint
        bw.push_bits(120, 8); // level_idc = 4.0
        bw.push_ue(0); // sps_id
        bw.push_ue(1); // chroma_format_idc = 4:2:0
        bw.push_ue(width);
        bw.push_ue(height);
        bw.push_bit(0); // conformance_window_flag
        bw.push_ue(0); // bit_depth_luma_minus8
        bw.push_ue(0); // bit_depth_chroma_minus8
        let mut nal = vec![crate::mp4::NAL_SPS << 1, 0x01];
        nal.extend_from_slice(&bw.finish());
        nal
    }

    #[test]
    fn sanitize_max_recording_duration_handles_invalid_and_valid_values() {
        assert_eq!(sanitize_max_recording_duration(None), None);
        assert_eq!(sanitize_max_recording_duration(Some(-1.0)), None);
        assert_eq!(sanitize_max_recording_duration(Some(0.0)), None);
        assert_eq!(sanitize_max_recording_duration(Some(-0.0)), None);
        assert_eq!(sanitize_max_recording_duration(Some(f64::NAN)), None);
        assert_eq!(sanitize_max_recording_duration(Some(f64::INFINITY)), None);
        assert_eq!(
            sanitize_max_recording_duration(Some(f64::NEG_INFINITY)),
            None
        );
        assert_eq!(
            sanitize_max_recording_duration(Some(10.5)),
            Some(Duration::from_secs_f64(10.5))
        );
    }

    #[test]
    fn refresh_parameter_sets_updates_dimensions_on_rotation() {
        let vps = vec![crate::mp4::NAL_VPS << 1, 0x01, 0x0C, 0x01, 0xFF];
        let pps = vec![crate::mp4::NAL_PPS << 1, 0x01, 0xC0, 0xF3];
        let sps_portrait = build_test_hevc_sps(1179, 2556);
        let sps_landscape = build_test_hevc_sps(2556, 1179);

        let mut params = None;
        let portrait_nals = [vps.as_slice(), sps_portrait.as_slice(), pps.as_slice()];
        assert!(refresh_parameter_sets(&mut params, &portrait_nals));
        assert_eq!(
            params.as_ref().map(|p| (p.width(), p.height())),
            Some((1179, 2556))
        );

        // Identical parameter sets report no change.
        assert!(!refresh_parameter_sets(&mut params, &portrait_nals));

        // Rotation emits updated VPS/SPS/PPS with swapped dimensions.
        let landscape_nals = [vps.as_slice(), sps_landscape.as_slice(), pps.as_slice()];
        assert!(refresh_parameter_sets(&mut params, &landscape_nals));
        assert_eq!(
            params.as_ref().map(|p| (p.width(), p.height())),
            Some((2556, 1179))
        );
    }

    #[tokio::test]
    async fn active_recording_drop_aborts_spawned_tasks() {
        let stop_flag = Arc::new(AtomicBool::new(false));
        let (video_tx, _) = tokio::sync::broadcast::channel(4);
        let (audio_tx, _) = tokio::sync::broadcast::channel(4);
        let audio_task = tokio::spawn(async {
            tokio::time::sleep(Duration::from_secs(60)).await;
        });
        let video_task = tokio::spawn(async {
            tokio::time::sleep(Duration::from_secs(60)).await;
        });
        let audio_abort = audio_task.abort_handle();
        let video_abort = video_task.abort_handle();

        let rec = ActiveRecording {
            stop_flag: Arc::clone(&stop_flag),
            status: Arc::new(Mutex::new(RecordingStatus {
                recording: true,
                output_path: None,
                frames: 0,
                keyframes: 0,
                rtp_packets: 0,
                bytes_written: 0,
                width: None,
                height: None,
                error: None,
            })),
            health: Arc::new(Mutex::new(StreamHealth::default())),
            video_tx,
            audio_tx,
            latest_keyframe: Arc::new(std::sync::Mutex::new(None)),
            audio_task: Some(audio_task),
            task: Some(video_task),
        };
        drop(rec);
        tokio::task::yield_now().await;

        assert!(stop_flag.load(Ordering::SeqCst));
        assert!(audio_abort.is_finished());
        assert!(video_abort.is_finished());
    }
}

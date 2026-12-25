//! Live CoreDevice `DisplayService` screen-sharing negotiation, HID auth gate,
//! and zero-ffmpeg HEVC RTP → ISO-BMFF MP4 recorder.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::{Duration, Instant};

use idevice::RemoteXpcClient;
use idevice::rsd::RsdHandshake;
use idevice::services::core_device::{
    CallInfoBlob, DisplayServiceClient, HevcDepacketizer, ReportBlock, RtpPacket, SenderReport,
    build_frame_ack, build_keyframe_request, build_liveness, build_screen_audio_offer,
    build_screen_video_offer, build_start_audio_parameters, build_start_video_parameters, is_rtcp,
    parse_answer_media_blob,
};
use idevice::tcp::handle::{AdapterHandle, UdpSocketHandle};
use idevice::xpc::{Dictionary as XpcDictionary, XPCObject};
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;
use tracing::{debug, warn};

use crate::error::{ProtocolError, ProtocolResult};
use crate::motion_meter::{MotionMeter, MotionReading};
use crate::mp4::{
    DEFAULT_TIMESCALE, Mp4Writer, ParameterSets, guarded_rtp_timestamp_delta, is_keyframe_nal,
    nal_type, sample_from_nals, split_annex_b_nals, ticks_from_duration,
};
use crate::verified_input::{HidWarmupPolicy, HidWarmupReceipt, wait_for_hid_warmup};

fn now_unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

const CLIENT_SUPPORTED_FEATURES: u64 = 140;

/// CoreDevice `DisplayService` RSD service name.
pub const DISPLAY_SERVICE_NAME: &str = "com.apple.coredevice.displayservice";

/// Default receiver bandwidth estimate (kbps) advertised in AVConference `RCTL` feedback.
pub const DEFAULT_RCTL_BWE_KBPS: u16 = 6_000;

/// Cadence for AVConference `RCTL` congestion-control feedback on active video streams.
pub const VIDEO_RCTL_INTERVAL: Duration = Duration::from_millis(50);

/// Cadence for RTCP RR + SDES liveness feedback on active video streams.
pub const VIDEO_LIVENESS_INTERVAL: Duration = Duration::from_secs(1);

/// Minimum cooldown between sequence-discontinuity `PLI+FIR` recovery requests.
pub const DISCONTINUITY_FIR_COOLDOWN: Duration = Duration::from_secs(1);

/// Stall duration without a decoded video access unit before emitting a `PLI+FIR` keyframe request.
pub const VIDEO_STALL_RECOVERY_INTERVAL: Duration = Duration::from_secs(3);

/// Periodic `PLI+FIR` IDR keyframe refresh cadence during live display streams and MP4 recordings
/// so recorded MP4 files have frequent seekable keyframes (~every 3 s) and cached in-memory
/// keyframes stay fresh for fast stream-backed screenshots.
pub const PERIODIC_RECORDING_KEYFRAME_INTERVAL: Duration = Duration::from_secs(3);

/// Minimum cooldown between explicit on-demand RTCP PLI+FIR keyframe requests triggered by
/// `subscribe_video()` or `request_keyframe()` (e.g. live HEVC stream screenshots or mirror joins).
pub const ON_DEMAND_KEYFRAME_COOLDOWN: Duration = Duration::from_millis(100);

/// Default age after which an uncleaned display stream marker is considered orphaned even if its
/// PID was recycled (6 hours).
pub const DEFAULT_ORPHAN_MARKER_TTL_MS: u64 = 6 * 60 * 60 * 1_000;

/// RTP sequence-number packet loss summary for an active or completed HEVC recording.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RtpPacketLossStats {
    pub total_packets: u64,
    pub lost_packets: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_loss_s: Option<f64>,
}

/// 16-bit wrap-safe RTP packet loss tracker used by [`ActiveRecording`].
#[derive(Debug, Clone)]
pub struct RtpPacketLossTracker {
    started_at: Instant,
    last_seq: Option<u16>,
    total_packets: u64,
    lost_packets: u64,
    first_loss_s: Option<f64>,
}

impl Default for RtpPacketLossTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl RtpPacketLossTracker {
    pub fn new() -> Self {
        Self::new_at(Instant::now())
    }

    pub fn new_at(started_at: Instant) -> Self {
        Self {
            started_at,
            last_seq: None,
            total_packets: 0,
            lost_packets: 0,
            first_loss_s: None,
        }
    }

    /// Record an incoming RTP packet sequence number and return the newly detected loss count.
    pub fn record_seq(&mut self, seq: u16, now: Instant) -> u64 {
        self.total_packets = self.total_packets.saturating_add(1);
        let Some(prev) = self.last_seq else {
            self.last_seq = Some(seq);
            return 0;
        };
        let diff = seq.wrapping_sub(prev);
        if diff == 0 || diff >= 0x8000 {
            // Duplicate or reordered older packet; do not advance watermark or falsely count loss.
            return 0;
        }
        self.last_seq = Some(seq);
        if diff > 1 {
            let gap = u64::from(diff - 1);
            self.lost_packets = self.lost_packets.saturating_add(gap);
            if self.first_loss_s.is_none() {
                self.first_loss_s =
                    Some(now.saturating_duration_since(self.started_at).as_secs_f64());
            }
            return gap;
        }
        0
    }

    pub const fn stats(&self) -> RtpPacketLossStats {
        RtpPacketLossStats {
            total_packets: self.total_packets,
            lost_packets: self.lost_packets,
            first_loss_s: self.first_loss_s,
        }
    }
}

/// Convert stream elapsed wall time into the 1024 Hz 16-bit wrapping clock expected by
/// Apple AVConference `RCTL` packets.
pub fn rctl_clock_1024hz(elapsed: Duration) -> u16 {
    ((elapsed.as_nanos().saturating_mul(1024) / 1_000_000_000) & 0xFFFF) as u16
}

/// Build a 32-byte Apple AVConference `RCTL` (RTCP APP, PT 204) feedback packet.
///
/// Masks `packets_received` to 12 bits (`packets_received & 0x0FFF`) in `body[16..18]` so the top
/// 4 bits (`burstyLoss[15:12]`) stay zero instead of spilling over at 4,096 packets and triggering
/// `dtscreencaptured`'s encoder freeze.
pub fn build_avconference_rctl(
    local_ssrc: u32,
    packets_received: u32,
    ms_since_last_pkt: u16,
    clock_1024hz: u16,
    bwe_kbps: u16,
) -> [u8; 32] {
    let mut pkt = [0u8; 32];
    // V=2, P=0, subtype=0, PT=204 (APP), length=7 32-bit words (32 bytes total).
    pkt[0..4].copy_from_slice(&[0x80, 0xCC, 0x00, 0x07]);
    pkt[4..8].copy_from_slice(&local_ssrc.to_be_bytes());
    pkt[8..12].copy_from_slice(b"RCTL");

    // 20-byte AVConference RCTL payload (`pkt[12..32]`):
    //   [0..4]:   version/flags header (0x85 0x00 0x00 0x04)
    //   [4..6]:   wrapping 16-bit packets received counter
    //   [6..10]:  reserved / zero
    //   [10..12]: ms since last received RTP packet
    //   [12..14]: 1024 Hz wrapping clock
    //   [14..16]: OWRD (0.0)
    //   [16..18]: burstyLoss[15:12] = 0 | (packets_received & 0x0FFF)
    //   [18..20]: BWE estimate in kbps
    let body = &mut pkt[12..32];
    body[0..4].copy_from_slice(&[0x85, 0x00, 0x00, 0x04]);
    body[4..6].copy_from_slice(&((packets_received & 0xFFFF) as u16).to_be_bytes());
    body[6..10].copy_from_slice(&[0, 0, 0, 0]);
    body[10..12].copy_from_slice(&ms_since_last_pkt.to_be_bytes());
    body[12..14].copy_from_slice(&clock_1024hz.to_be_bytes());
    body[14..16].copy_from_slice(&0u16.to_be_bytes());
    body[16..18].copy_from_slice(&((packets_received & 0x0FFF) as u16).to_be_bytes());
    body[18..20].copy_from_slice(&bwe_kbps.to_be_bytes());
    pkt
}

/// Live RTCP/RCTL receiver state driving 50 ms `RCTL`, 1 s RR+SDES liveness, 1 s discontinuity
/// `PLI+FIR` recovery, and 3 s stall `PLI+FIR` recovery on iOS HEVC display streams.
#[derive(Debug, Clone)]
pub struct RtcpReceiverStats {
    local_ssrc: u32,
    remote_ssrc: u32,
    cname: String,
    started_at: Instant,
    packets_received: u32,
    last_rtp_at: Option<Instant>,
    last_frame_at: Option<Instant>,
    base_seq: Option<u16>,
    last_seq: Option<u16>,
    seq_cycles: u32,
    expected_prior: u32,
    received_prior: u32,
    last_sr_lsr: u32,
    last_sr_at: Option<Instant>,
    last_fir_at: Option<Instant>,
    fir_seq: u8,
    bwe_kbps: u16,
}

impl RtcpReceiverStats {
    pub fn new(local_ssrc: u32, initial_remote_ssrc: u32, cname: impl Into<String>) -> Self {
        Self::new_at(local_ssrc, initial_remote_ssrc, cname, Instant::now())
    }

    pub fn new_at(
        local_ssrc: u32,
        initial_remote_ssrc: u32,
        cname: impl Into<String>,
        started_at: Instant,
    ) -> Self {
        Self {
            local_ssrc,
            remote_ssrc: initial_remote_ssrc,
            cname: cname.into(),
            started_at,
            packets_received: 0,
            last_rtp_at: None,
            last_frame_at: None,
            base_seq: None,
            last_seq: None,
            seq_cycles: 0,
            expected_prior: 0,
            received_prior: 0,
            last_sr_lsr: 0,
            last_sr_at: None,
            last_fir_at: None,
            fir_seq: 0,
            bwe_kbps: DEFAULT_RCTL_BWE_KBPS,
        }
    }

    pub const fn remote_ssrc(&self) -> u32 {
        self.remote_ssrc
    }

    pub const fn packets_received(&self) -> u32 {
        self.packets_received
    }

    /// Observe an incoming RTP packet. Returns `true` when a forward sequence-number gap
    /// occurred and the 1 s discontinuity `PLI+FIR` cooldown has elapsed.
    pub fn on_rtp_packet(&mut self, ssrc: u32, seq: u16, now: Instant) -> bool {
        if ssrc != 0 {
            self.remote_ssrc = ssrc;
        }
        self.packets_received = self.packets_received.wrapping_add(1);
        self.last_rtp_at = Some(now);

        let Some(prev) = self.last_seq else {
            self.base_seq = Some(seq);
            self.last_seq = Some(seq);
            return false;
        };

        let diff = seq.wrapping_sub(prev);
        if diff == 0 || diff >= 0x8000 {
            return false;
        }
        if seq < prev {
            self.seq_cycles = self.seq_cycles.wrapping_add(1 << 16);
        }
        self.last_seq = Some(seq);

        if diff > 1 && self.remote_ssrc != 0 {
            let cooldown_ok = self.last_fir_at.is_none_or(|last| {
                now.saturating_duration_since(last) >= DISCONTINUITY_FIR_COOLDOWN
            });
            return cooldown_ok;
        }
        false
    }

    /// Observe an incoming RTCP packet (extracting Sender Report SSRC & LSR timestamp).
    pub fn on_rtcp_packet(&mut self, data: &[u8], now: Instant) -> Option<u32> {
        let sr = SenderReport::parse_first(data)?;
        if sr.ssrc != 0 {
            self.remote_ssrc = sr.ssrc;
        }
        self.last_sr_lsr = sr.ntp_middle;
        self.last_sr_at = Some(now);
        Some(sr.ssrc)
    }

    /// Record that a complete HEVC access unit was assembled from RTP.
    pub fn on_frame_emitted(&mut self, now: Instant) {
        self.last_frame_at = Some(now);
    }

    /// Returns `true` when no frame has arrived for [`VIDEO_STALL_RECOVERY_INTERVAL`] (3 s) and
    /// enough time has passed since the last `PLI+FIR` to trigger stall recovery.
    pub fn should_send_stall_recovery(&self, now: Instant) -> bool {
        if self.remote_ssrc == 0 {
            return false;
        }
        let ref_frame_at = self.last_frame_at.unwrap_or(self.started_at);
        if now.saturating_duration_since(ref_frame_at) < VIDEO_STALL_RECOVERY_INTERVAL {
            return false;
        }
        self.last_fir_at
            .is_none_or(|last| now.saturating_duration_since(last) >= VIDEO_STALL_RECOVERY_INTERVAL)
    }

    /// Build a 32-byte `RCTL` packet with 1024 Hz clock and 12-bit masked packet counter.
    pub fn build_rctl(&self, now: Instant) -> [u8; 32] {
        let ms_since_last = self
            .last_rtp_at
            .map(|t| {
                now.saturating_duration_since(t)
                    .as_millis()
                    .min(u16::MAX as u128) as u16
            })
            .unwrap_or(0);
        let clock = rctl_clock_1024hz(now.saturating_duration_since(self.started_at));
        build_avconference_rctl(
            self.local_ssrc,
            self.packets_received,
            ms_since_last,
            clock,
            self.bwe_kbps,
        )
    }

    fn build_report_block(&mut self, now: Instant) -> Option<ReportBlock> {
        if self.remote_ssrc == 0 {
            return None;
        }
        let highest_seq = self
            .last_seq
            .map(|s| self.seq_cycles | u32::from(s))
            .unwrap_or(0);
        let expected = self
            .base_seq
            .map(|base| highest_seq.wrapping_sub(u32::from(base)).wrapping_add(1))
            .unwrap_or(0);
        let cumulative_lost = expected
            .saturating_sub(self.packets_received)
            .min(0x00FF_FFFF);

        let expected_interval = expected.saturating_sub(self.expected_prior);
        let received_interval = self.packets_received.saturating_sub(self.received_prior);
        self.expected_prior = expected;
        self.received_prior = self.packets_received;
        let lost_interval = expected_interval.saturating_sub(received_interval);
        let fraction_lost = if expected_interval == 0 || lost_interval == 0 {
            0
        } else {
            ((u64::from(lost_interval) * 256) / u64::from(expected_interval)).min(255) as u8
        };

        let dlsr = self
            .last_sr_at
            .map(|sr_at| {
                let elapsed = now.saturating_duration_since(sr_at);
                ((elapsed.as_nanos().saturating_mul(65_536)) / 1_000_000_000).min(u32::MAX as u128)
                    as u32
            })
            .unwrap_or(0);

        Some(ReportBlock {
            source_ssrc: self.remote_ssrc,
            fraction_lost,
            cumulative_lost,
            highest_seq,
            jitter: 0,
            lsr: self.last_sr_lsr,
            dlsr,
        })
    }

    /// Build a compound RTCP RR + SDES liveness packet.
    pub fn build_liveness_packet(&mut self, now: Instant) -> Vec<u8> {
        let blocks: Vec<ReportBlock> = self.build_report_block(now).into_iter().collect();
        build_liveness(self.local_ssrc, &self.cname, &blocks)
    }

    /// Build a compound RTCP RR + SDES + PLI + FIR keyframe recovery packet and update cooldown.
    pub fn build_pli_fir_packet(&mut self, now: Instant) -> Option<Vec<u8>> {
        if self.remote_ssrc == 0 {
            return None;
        }
        let blocks: Vec<ReportBlock> = self.build_report_block(now).into_iter().collect();
        self.fir_seq = self.fir_seq.wrapping_add(1);
        self.last_fir_at = Some(now);
        Some(build_keyframe_request(
            self.local_ssrc,
            &self.cname,
            self.remote_ssrc,
            &blocks,
            self.fir_seq,
        ))
    }
}

/// Extract a non-zero RTP SSRC from an Apple `avcMediaStreamNegotiatorMediaBlob` offer or answer.
pub fn extract_remote_ssrc_from_answer_blob(answer_bytes: &[u8]) -> Option<u32> {
    let blob = parse_answer_media_blob(answer_bytes).ok()?;
    for group in &blob.stream_groups {
        for s in &group.streams {
            if s.rtp_ssrc != 0 {
                return Some(s.rtp_ssrc);
            }
        }
        if let Some(u1) = &group.settings_u1 {
            if u1.rtp_ssrc != 0 {
                return Some(u1.rtp_ssrc);
            }
        }
    }
    None
}

/// Extract a stream identifier / remote SSRC from a CoreDevice `startMediaStream` reply plist.
///
/// Inspects direct numeric keys (`identifier`, `streamIdentifier`, `ssrc`) as well as embedded
/// `avcMediaStreamNegotiatorMediaBlob` / `negotiation` binary payloads recursively.
pub fn extract_remote_ssrc_from_start_response(val: &plist::Value) -> Option<u32> {
    fn visit(v: &plist::Value, depth: usize) -> Option<u32> {
        if depth > 6 {
            return None;
        }
        match v {
            plist::Value::Dictionary(dict) => {
                for key in ["identifier", "streamIdentifier", "remoteSSRC", "ssrc"] {
                    if let Some(id_val) = dict.get(key) {
                        if let Some(u) = id_val.as_unsigned_integer() {
                            if let Ok(u32_id) = u32::try_from(u) {
                                if u32_id != 0 {
                                    return Some(u32_id);
                                }
                            }
                        } else if let Some(i) = id_val.as_signed_integer() {
                            if let Ok(u32_id) = u32::try_from(i) {
                                if u32_id != 0 {
                                    return Some(u32_id);
                                }
                            }
                        }
                    }
                }
                for key in [
                    "avcMediaStreamNegotiatorMediaBlob",
                    "negotiation",
                    "mediaBlob",
                    "answer",
                ] {
                    if let Some(bytes) = dict.get(key).and_then(plist::Value::as_data) {
                        if let Some(ssrc) = extract_remote_ssrc_from_answer_blob(bytes) {
                            return Some(ssrc);
                        }
                    }
                }
                for child in dict.values() {
                    if let Some(found) = visit(child, depth + 1) {
                        return Some(found);
                    }
                }
                None
            }
            plist::Value::Array(items) => {
                for item in items {
                    if let Some(found) = visit(item, depth + 1) {
                        return Some(found);
                    }
                }
                None
            }
            plist::Value::Data(bytes) => extract_remote_ssrc_from_answer_blob(bytes),
            _ => None,
        }
    }
    visit(val, 0)
}

/// Build a direct CoreDevice RemoteXPC `stopMediaStream` payload targeting only the given stream
/// identifiers (`stopAll: false`, `identifiers: [XPCObject::UInt64]`).
///
/// Bypasses `idevice 0.1.68`'s `DisplayServiceClient::stop_media_stream` (which hardcodes
/// `stopAll: true`) and ensures `identifiers` are encoded as XPC `UInt64` rather than `Int64`.
pub fn build_selective_stop_media_stream_xpc(identifiers: &[u32]) -> XPCObject {
    let mut unique = BTreeSet::new();
    for &id in identifiers {
        if id != 0 {
            unique.insert(id);
        }
    }
    let id_array: Vec<XPCObject> = unique
        .into_iter()
        .map(|id| XPCObject::UInt64(u64::from(id)))
        .collect();

    let mut input = XpcDictionary::new();
    input.insert("stopAll".into(), XPCObject::Bool(false));
    input.insert("identifiers".into(), XPCObject::Array(id_array));

    let mut core_device_version = XpcDictionary::new();
    core_device_version.insert("originalComponentsCount".into(), XPCObject::Int64(2));
    core_device_version.insert(
        "components".into(),
        XPCObject::Array(vec![
            XPCObject::UInt64(629),
            XPCObject::UInt64(3),
            XPCObject::UInt64(0),
            XPCObject::UInt64(0),
            XPCObject::UInt64(0),
        ]),
    );
    core_device_version.insert("stringValue".into(), XPCObject::String("629.3".into()));

    let mut req = XpcDictionary::new();
    req.insert(
        "CoreDevice.CoreDeviceDDIProtocolVersion".into(),
        XPCObject::Int64(2),
    );
    req.insert(
        "CoreDevice.featureIdentifier".into(),
        XPCObject::String("com.apple.coredevice.feature.stopmediastream".into()),
    );
    req.insert(
        "CoreDevice.actionIdentifier".into(),
        XPCObject::String("com.apple.coredevice.action.mediastreamstop".into()),
    );
    req.insert(
        "CoreDevice.action".into(),
        XPCObject::Dictionary(XpcDictionary::new()),
    );
    req.insert(
        "CoreDevice.coreDeviceVersion".into(),
        XPCObject::Dictionary(core_device_version),
    );
    req.insert(
        "CoreDevice.deviceIdentifier".into(),
        XPCObject::String(uuid::Uuid::new_v4().to_string()),
    );
    req.insert(
        "CoreDevice.invocationIdentifier".into(),
        XPCObject::String(uuid::Uuid::new_v4().to_string()),
    );
    req.insert("CoreDevice.input".into(), XPCObject::Dictionary(input));

    XPCObject::Dictionary(req)
}

/// Send a selective `stopMediaStream` (`stopAll: false`, `identifiers: [ssrc, ...]`) over a fresh
/// RemoteXPC connection to `com.apple.coredevice.displayservice`.
pub async fn stop_media_streams_by_ssrc(
    adapter: &mut AdapterHandle,
    display_service_port: u16,
    ssrcs: &[u32],
    timeout: Duration,
) -> ProtocolResult<()> {
    let unique: Vec<u32> = ssrcs
        .iter()
        .copied()
        .filter(|&s| s != 0)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    if unique.is_empty() {
        return Ok(());
    }

    tokio::time::timeout(timeout, async {
        let stream = adapter.connect(display_service_port).await?;
        let mut xpc =
            RemoteXpcClient::new(Box::new(stream) as Box<dyn idevice::ReadWrite + 'static>)
                .await
                .map_err(ProtocolError::Idevice)?;
        xpc.do_handshake().await.map_err(ProtocolError::Idevice)?;
        let req = build_selective_stop_media_stream_xpc(&unique);
        xpc.send_object(req, true)
            .await
            .map_err(ProtocolError::Idevice)?;
        let reply = xpc.recv().await.map_err(ProtocolError::Idevice)?;
        if let Some(dict) = reply.as_dictionary() {
            if let Some(err_val) = dict.get("CoreDevice.error") {
                return Err(ProtocolError::Service {
                    service: DISPLAY_SERVICE_NAME.to_string(),
                    message: format!("selective stopMediaStream failed: {err_val:?}"),
                });
            }
        }
        Ok(())
    })
    .await
    .map_err(|_| {
        ProtocolError::Timeout(format!(
            "selective stopMediaStream timed out after {:.1}s",
            timeout.as_secs_f64()
        ))
    })?
}

/// Persisted marker describing a DisplayService media stream owned by an `agent-iphone` process
/// so crashed/orphaned streams can be reaped selectively without disturbing live sessions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DisplayStreamMarker {
    pub pid: u32,
    pub session_id: String,
    pub ssrcs: Vec<u32>,
    pub created_unix_ms: u64,
}

/// Default on-disk registry path for active `agent-iphone` DisplayService stream markers.
pub fn default_display_stream_markers_path() -> PathBuf {
    dirs::cache_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("agent-iphone")
        .join("display-streams.json")
}

fn is_local_process_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    if pid == std::process::id() {
        return true;
    }
    #[cfg(target_os = "linux")]
    {
        Path::new(&format!("/proc/{pid}")).exists()
    }
    #[cfg(all(unix, not(target_os = "linux")))]
    {
        std::process::Command::new("kill")
            .args(["-0", &pid.to_string()])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }
    #[cfg(not(unix))]
    {
        false
    }
}

/// Partition persisted stream markers into `(orphan_ssrcs_to_stop, still_live_markers)`.
///
/// A marker is considered orphaned when its owning process is no longer alive OR when its
/// timestamp exceeds `stale_ttl_ms`.
pub fn collect_orphan_stream_ssrcs(
    markers: &[DisplayStreamMarker],
    is_pid_alive: impl Fn(u32) -> bool,
    now_unix_ms: u64,
    stale_ttl_ms: u64,
) -> (Vec<u32>, Vec<DisplayStreamMarker>) {
    let mut orphan_ssrcs = BTreeSet::new();
    let mut live = Vec::new();

    for m in markers {
        let stale = now_unix_ms.saturating_sub(m.created_unix_ms) >= stale_ttl_ms;
        if stale || !is_pid_alive(m.pid) {
            for &s in &m.ssrcs {
                if s != 0 {
                    orphan_ssrcs.insert(s);
                }
            }
        } else {
            live.push(m.clone());
        }
    }

    (orphan_ssrcs.into_iter().collect(), live)
}

fn load_display_stream_markers(path: &Path) -> Vec<DisplayStreamMarker> {
    let Ok(bytes) = std::fs::read(path) else {
        return Vec::new();
    };
    serde_json::from_slice(&bytes).unwrap_or_default()
}

fn save_display_stream_markers(path: &Path, markers: &[DisplayStreamMarker]) {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(bytes) = serde_json::to_vec(markers) {
        let _ = std::fs::write(path, bytes);
    }
}

fn upsert_display_stream_marker(path: &Path, session_id: &str, ssrcs: &[u32]) {
    let unique: Vec<u32> = ssrcs
        .iter()
        .copied()
        .filter(|&s| s != 0)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    if unique.is_empty() {
        return;
    }
    let mut markers = load_display_stream_markers(path);
    let now = now_unix_ms();
    let pid = std::process::id();
    if let Some(existing) = markers
        .iter_mut()
        .find(|m| m.pid == pid && m.session_id == session_id)
    {
        let mut merged: BTreeSet<u32> = existing.ssrcs.iter().copied().collect();
        merged.extend(unique);
        existing.ssrcs = merged.into_iter().collect();
    } else {
        markers.push(DisplayStreamMarker {
            pid,
            session_id: session_id.to_string(),
            ssrcs: unique,
            created_unix_ms: now,
        });
    }
    save_display_stream_markers(path, &markers);
}

fn remove_display_stream_marker(path: &Path, session_id: &str) {
    let mut markers = load_display_stream_markers(path);
    let pid = std::process::id();
    let before = markers.len();
    markers.retain(|m| !(m.pid == pid && m.session_id == session_id));
    if markers.len() != before {
        save_display_stream_markers(path, &markers);
    }
}

/// Reap any DisplayService media streams left behind by crashed `agent-iphone` processes by
/// sending selective `stopMediaStream` (`stopAll: false`) for ONLY those orphaned SSRCs.
///
/// Returns the number of orphaned SSRCs stopped.
pub async fn reap_orphaned_display_streams(
    adapter: &mut AdapterHandle,
    handshake: &RsdHandshake,
    timeout: Duration,
) -> ProtocolResult<usize> {
    let Some(svc) = handshake.services.get(DISPLAY_SERVICE_NAME) else {
        return Ok(0);
    };
    let path = default_display_stream_markers_path();
    let markers = load_display_stream_markers(&path);
    if markers.is_empty() {
        return Ok(0);
    }
    let (orphan_ssrcs, live_markers) = collect_orphan_stream_ssrcs(
        &markers,
        is_local_process_alive,
        now_unix_ms(),
        DEFAULT_ORPHAN_MARKER_TTL_MS,
    );
    if orphan_ssrcs.is_empty() {
        if live_markers.len() < markers.len() {
            save_display_stream_markers(&path, &live_markers);
        }
        return Ok(0);
    }
    let count = orphan_ssrcs.len();
    debug!("reaping {count} orphaned DisplayService stream SSRC(s) selectively: {orphan_ssrcs:?}");
    match stop_media_streams_by_ssrc(adapter, svc.port, &orphan_ssrcs, timeout).await {
        Ok(()) => {
            save_display_stream_markers(&path, &live_markers);
            Ok(count)
        }
        Err(ProtocolError::Service { message, .. }) if message.contains("9009") => {
            // CoreDevice error 9009 ("Unable to stop media stream. Invalid request sent.") means
            // those dead-PID SSRCs are already gone on the device; prune them so stale markers do
            // not accumulate forever across CLI invocations.
            debug!(
                "orphaned DisplayService SSRCs already absent on device ({message}); pruning {} stale marker(s)",
                markers.len().saturating_sub(live_markers.len())
            );
            save_display_stream_markers(&path, &live_markers);
            Ok(0)
        }
        Err(err) => Err(err),
    }
}

#[derive(Clone)]
struct StreamStopContext {
    adapter: AdapterHandle,
    display_service_port: u16,
    client_session_id: String,
    video_local_ssrc: Option<u32>,
    audio_remote_ssrc: Arc<AtomicU32>,
    video_remote_ssrc: Arc<AtomicU32>,
    video_peer_port: u16,
}

impl StreamStopContext {
    fn collected_remote_ssrcs(&self) -> Vec<u32> {
        let mut ssrcs = Vec::with_capacity(2);
        let a = self.audio_remote_ssrc.load(Ordering::Acquire);
        if a != 0 {
            ssrcs.push(a);
        }
        let v = self.video_remote_ssrc.load(Ordering::Acquire);
        if v != 0 && v != a {
            ssrcs.push(v);
        }
        ssrcs
    }
}

async fn stop_stream_selectively_or_fallback(
    client: &mut DisplayServiceClient<Box<dyn idevice::ReadWrite + 'static>>,
    stop_ctx: Option<&mut StreamStopContext>,
    timeout: Duration,
) {
    if let Some(ctx) = stop_ctx {
        let path = default_display_stream_markers_path();
        remove_display_stream_marker(&path, &ctx.client_session_id);
        let ssrcs = ctx.collected_remote_ssrcs();
        if !ssrcs.is_empty() {
            match stop_media_streams_by_ssrc(
                &mut ctx.adapter,
                ctx.display_service_port,
                &ssrcs,
                timeout,
            )
            .await
            {
                Ok(()) => {
                    debug!("stopped DisplayService stream(s) selectively: {ssrcs:?}");
                    return;
                }
                Err(err) => {
                    debug!(
                        "selective stopMediaStream failed ({err}); falling back to client.stop_media_stream()"
                    );
                }
            }
        }
    }
    let _ = tokio::time::timeout(timeout, client.stop_media_stream()).await;
}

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

/// Constant 14-byte malformed trailing footer appended by iOS `DisplayService` after the final
/// fragment of every coded-slice HEVC VCL NAL (`04f00ac0000003000004ec0ab003`).
///
/// Apple's `avconferenced` strips this footer before feeding VideoToolbox; stripping it here
/// prevents decoder errors and motion-smear artifacts on strict HEVC decoders.
pub const DISPLAY_SERVICE_HEVC_SLICE_FOOTER: [u8; 14] = [
    0x04, 0xf0, 0x0a, 0xc0, 0x00, 0x00, 0x03, 0x00, 0x00, 0x04, 0xec, 0x0a, 0xb0, 0x03,
];

/// Strip [`DISPLAY_SERVICE_HEVC_SLICE_FOOTER`] from the end of a depacketized HEVC coded-slice
/// VCL NAL (`nal_type <= 31`) when present. Non-VCL NALs (VPS/SPS/PPS/SEI/AUD) and slices without
/// the footer are returned unchanged.
pub fn strip_display_service_hevc_footer(nal: &[u8]) -> &[u8] {
    if nal.len() > 2 + DISPLAY_SERVICE_HEVC_SLICE_FOOTER.len()
        && nal_type(nal) <= 31
        && nal.ends_with(&DISPLAY_SERVICE_HEVC_SLICE_FOOTER)
    {
        &nal[..nal.len() - DISPLAY_SERVICE_HEVC_SLICE_FOOTER.len()]
    } else {
        nal
    }
}

/// Structured classification for CoreDevice `DisplayService` / `dtremotedisplayd` errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DisplayServiceErrorKind {
    /// CoreDevice error `9022` (`MEDIA_IN_USE`): a foreground app (e.g. Camera, Voice Memos)
    /// holds the camera/microphone sensor and blocks `dtremotedisplayd` mirroring.
    MediaSensorInUse,
    /// Media stream server reported inactive or no active session.
    StreamInactive,
    /// Stream negotiation or frame read timed out.
    Timeout,
    /// Unclassified DisplayService error.
    Other,
}

/// Classify a `DisplayService` error message into a structured [`DisplayServiceErrorKind`].
pub fn classify_display_service_error(msg: &str) -> DisplayServiceErrorKind {
    if is_coredevice_error_9022(msg) {
        return DisplayServiceErrorKind::MediaSensorInUse;
    }
    let lower = msg.to_ascii_lowercase();
    if lower.contains("timed out") || lower.contains("timeout") {
        return DisplayServiceErrorKind::Timeout;
    }
    if lower.contains("not active") || lower.contains("inactive") || lower.contains("no active") {
        return DisplayServiceErrorKind::StreamInactive;
    }
    DisplayServiceErrorKind::Other
}

/// Returns `true` if a CoreDevice error string represents media-in-use conflict `9022`.
pub fn is_coredevice_error_9022(msg: &str) -> bool {
    msg.contains("9022")
        || msg.to_ascii_lowercase().contains("media_in_use")
        || msg.to_ascii_lowercase().contains("media in use")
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

/// Async wrapper around [`normalize_png_16bit_to_8bit`] that returns 8-bit PNGs zero-copy
/// and offloads 16-bit Display-P3 PNG decode/re-encode onto `tokio::task::spawn_blocking`.
pub async fn normalize_png_16bit_to_8bit_async(png_bytes: Vec<u8>) -> ProtocolResult<Vec<u8>> {
    if !is_16bit_png(&png_bytes) {
        return Ok(png_bytes);
    }
    tokio::task::spawn_blocking(move || normalize_png_16bit_to_8bit(&png_bytes))
        .await
        .map_err(|e| {
            ProtocolError::InvalidArgument(format!("PNG normalization task failed: {e}"))
        })?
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
    audio_remote_ssrc: Option<Arc<AtomicU32>>,
    marker_session_id: Option<String>,
    mut first_audio_tx: Option<tokio::sync::oneshot::Sender<()>>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut marker_recorded = false;
        while let Ok(dg) = audio_udp.recv().await {
            if !is_rtcp(&dg.data)
                && !dg.data.is_empty()
                && let Some(ch) = first_audio_tx.take()
            {
                let _ = ch.send(());
            }
            if let Some(ref ssrc_slot) = audio_remote_ssrc {
                let learned_ssrc = if is_rtcp(&dg.data) {
                    SenderReport::parse_first(&dg.data).map(|sr| sr.ssrc)
                } else {
                    RtpPacket::parse(&dg.data).map(|pkt| pkt.ssrc)
                };
                if let Some(ssrc) = learned_ssrc
                    && ssrc != 0
                {
                    let prev = ssrc_slot.swap(ssrc, Ordering::AcqRel);
                    if prev != ssrc && !marker_recorded {
                        marker_recorded = true;
                        if let Some(ref sid) = marker_session_id {
                            let sid = sid.clone();
                            drop(tokio::task::spawn_blocking(move || {
                                upsert_display_stream_marker(
                                    &default_display_stream_markers_path(),
                                    &sid,
                                    &[ssrc],
                                );
                            }));
                        }
                    }
                }
            }
            if audio_tx.receiver_count() == 0 {
                continue;
            }
            if is_rtcp(&dg.data) {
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

/// Tune [`HidWarmupPolicy`] for `AudioOnly` HID gates so the first received audio RTP packet
/// wakes the gate quickly (~120 ms settle instead of the 500 ms video-less fallback), while
/// ensuring silent streams still cap total wait at `policy.fallback_settle`.
pub(crate) fn audio_only_warmup_policy(
    has_video: bool,
    policy: HidWarmupPolicy,
) -> HidWarmupPolicy {
    if has_video {
        return policy;
    }
    let audio_wait_cap = policy.first_rtp_timeout.min(Duration::from_millis(250));
    HidWarmupPolicy {
        first_rtp_timeout: audio_wait_cap,
        post_rtp_settle: policy.post_rtp_settle.min(Duration::from_millis(120)),
        fallback_settle: policy.fallback_settle.saturating_sub(audio_wait_cap),
        ..policy
    }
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
    stop_ctx: Option<StreamStopContext>,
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
    keyframe_requested: Arc<AtomicBool>,
    keyframe_notify: Arc<tokio::sync::Notify>,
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
            stop_ctx,
        } = stream;
        let (video_tx, _) = tokio::sync::broadcast::channel(32);
        let (audio_tx, _) = tokio::sync::broadcast::channel(256);
        let alive = Arc::new(AtomicBool::new(true));
        let health = Arc::new(std::sync::Mutex::new(StreamHealth {
            stream_alive: true,
            ..StreamHealth::default()
        }));
        let latest_keyframe = Arc::new(std::sync::Mutex::new(None));
        let keyframe_requested = Arc::new(AtomicBool::new(false));
        let keyframe_notify = Arc::new(tokio::sync::Notify::new());

        let audio_remote_ssrc = stop_ctx.as_ref().map(|c| Arc::clone(&c.audio_remote_ssrc));
        let marker_session_id = stop_ctx.as_ref().map(|c| c.client_session_id.clone());

        let (audio_wakeup_tx, audio_wakeup_rx) = if video_udp.is_none() {
            let (tx, rx) = tokio::sync::oneshot::channel();
            (Some(tx), Some(rx))
        } else {
            (None, None)
        };

        let t_audio = spawn_audio_tap(
            audio_udp,
            audio_tx.clone(),
            Some(Arc::clone(&alive)),
            Some(Arc::clone(&health)),
            audio_remote_ssrc,
            marker_session_id.clone(),
            audio_wakeup_tx,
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
            let kf_req_bg = Arc::clone(&keyframe_requested);
            let kf_notify_bg = Arc::clone(&keyframe_notify);
            let local_ssrc = stop_ctx
                .as_ref()
                .and_then(|c| c.video_local_ssrc)
                .unwrap_or_else(|| uuid::Uuid::new_v4().as_u128() as u32);
            let video_remote_ssrc_slot =
                stop_ctx.as_ref().map(|c| Arc::clone(&c.video_remote_ssrc));
            let initial_remote_ssrc = video_remote_ssrc_slot
                .as_ref()
                .map(|a| a.load(Ordering::Acquire))
                .unwrap_or(0);
            let mut peer_port = stop_ctx
                .as_ref()
                .map(|c| c.video_peer_port)
                .unwrap_or(50001);
            let cname = marker_session_id
                .clone()
                .unwrap_or_else(|| "agent-iphone".to_string());

            let t_video = tokio::spawn(async move {
                let mut tx = Some(first_rtp_tx);
                let mut depacketizer = HevcDepacketizer::new();
                let mut motion_meter = MotionMeter::default();
                let mut rctl_watchdog = RctlFreezeWatchdog::default();
                let mut keyframe_watchdog =
                    KeyframeStallWatchdog::new(DEFAULT_KEYFRAME_STALL_TIMEOUT);
                let mut rtcp_stats = RtcpReceiverStats::new(local_ssrc, initial_remote_ssrc, cname);
                let mut params: Option<ParameterSets> = None;
                let mut packets: u64 = 0;
                let mut frame_seq: u64 = 0;
                let mut last_rctl_sent = Instant::now();
                let mut last_liveness_sent = Instant::now();
                let mut last_keyframe_at = Instant::now();
                let mut last_periodic_fir_at = Instant::now();
                let mut last_on_demand_fir_at: Option<Instant> = None;
                let mut marker_recorded = initial_remote_ssrc != 0;

                loop {
                    let now = Instant::now();
                    if kf_req_bg.swap(false, Ordering::AcqRel)
                        && last_on_demand_fir_at
                            .map(|t| {
                                now.saturating_duration_since(t) >= ON_DEMAND_KEYFRAME_COOLDOWN
                            })
                            .unwrap_or(true)
                        && let Some(kf_req) = rtcp_stats.build_pli_fir_packet(now)
                    {
                        last_on_demand_fir_at = Some(now);
                        last_periodic_fir_at = now;
                        debug!("video stream requesting on-demand IDR keyframe via PLI+FIR");
                        let _ = video_udp.send_to(peer_port, kf_req).await;
                    }
                    if now.saturating_duration_since(last_rctl_sent) >= VIDEO_RCTL_INTERVAL {
                        last_rctl_sent = now;
                        let rctl = rtcp_stats.build_rctl(now);
                        let _ = video_udp.send_to(peer_port, rctl.to_vec()).await;
                    }
                    if now.saturating_duration_since(last_liveness_sent) >= VIDEO_LIVENESS_INTERVAL
                    {
                        last_liveness_sent = now;
                        let liveness = rtcp_stats.build_liveness_packet(now);
                        let _ = video_udp.send_to(peer_port, liveness).await;
                        let needs_periodic_kf = now.saturating_duration_since(last_keyframe_at)
                            >= PERIODIC_RECORDING_KEYFRAME_INTERVAL
                            && now.saturating_duration_since(last_periodic_fir_at)
                                >= PERIODIC_RECORDING_KEYFRAME_INTERVAL;
                        if (rtcp_stats.should_send_stall_recovery(now) || needs_periodic_kf)
                            && let Some(kf_req) = rtcp_stats.build_pli_fir_packet(now)
                        {
                            last_periodic_fir_at = now;
                            debug!(
                                "video stream requesting IDR keyframe via PLI+FIR (periodic={needs_periodic_kf})"
                            );
                            let _ = video_udp.send_to(peer_port, kf_req).await;
                        }
                    }

                    let recv_res = tokio::select! {
                        biased;
                        _ = kf_notify_bg.notified() => continue,
                        res = tokio::time::timeout(VIDEO_RCTL_INTERVAL, video_udp.recv()) => res,
                    };
                    match recv_res {
                        Ok(Ok(dg)) => {
                            let recv_now = Instant::now();
                            if dg.source_port != 0 {
                                peer_port = dg.source_port;
                            }
                            if is_rtcp(&dg.data) {
                                if let Some(sr_ssrc) = rtcp_stats.on_rtcp_packet(&dg.data, recv_now)
                                    && sr_ssrc != 0
                                    && let Some(ref slot) = video_remote_ssrc_slot
                                {
                                    slot.store(sr_ssrc, Ordering::Release);
                                    if !marker_recorded {
                                        marker_recorded = true;
                                        if let Some(ref sid) = marker_session_id {
                                            let sid = sid.clone();
                                            drop(tokio::task::spawn_blocking(move || {
                                                upsert_display_stream_marker(
                                                    &default_display_stream_markers_path(),
                                                    &sid,
                                                    &[sr_ssrc],
                                                );
                                            }));
                                        }
                                    }
                                }
                                continue;
                            }
                            if let Some(ch) = tx.take() {
                                let _ = ch.send(());
                            }
                            let Some(pkt) = RtpPacket::parse(&dg.data) else {
                                continue;
                            };
                            packets += 1;
                            if pkt.ssrc != 0
                                && let Some(ref slot) = video_remote_ssrc_slot
                            {
                                let prev = slot.swap(pkt.ssrc, Ordering::AcqRel);
                                if prev != pkt.ssrc && !marker_recorded {
                                    marker_recorded = true;
                                    let ssrc = pkt.ssrc;
                                    if let Some(ref sid) = marker_session_id {
                                        let sid = sid.clone();
                                        drop(tokio::task::spawn_blocking(move || {
                                            upsert_display_stream_marker(
                                                &default_display_stream_markers_path(),
                                                &sid,
                                                &[ssrc],
                                            );
                                        }));
                                    }
                                }
                            }
                            if rtcp_stats.on_rtp_packet(pkt.ssrc, pkt.sequence_number, recv_now)
                                && let Some(kf_req) = rtcp_stats.build_pli_fir_packet(recv_now)
                            {
                                debug!("RTP sequence discontinuity detected; sending PLI+FIR");
                                let _ = video_udp.send_to(peer_port, kf_req).await;
                            }
                            if pkt.marker {
                                let ack = build_frame_ack(local_ssrc, pkt.timestamp);
                                let _ = video_udp.send_to(peer_port, ack).await;
                            }
                            if rctl_watchdog.record_packet(pkt.timestamp) {
                                depacketizer = HevcDepacketizer::new();
                                rctl_watchdog.mark_recovered();
                                if let Some(kf_req) = rtcp_stats.build_pli_fir_packet(recv_now) {
                                    let _ = video_udp.send_to(peer_port, kf_req).await;
                                }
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
                            let nals: Vec<&[u8]> = split_annex_b_nals(&annex_b)
                                .into_iter()
                                .map(strip_display_service_hevc_footer)
                                .collect();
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
                            rtcp_stats.on_frame_emitted(recv_now);
                            keyframe_watchdog.record_frame(is_key, recv_now);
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
                                    last_keyframe_at = recv_now;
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
            // Audio-only gate (default): wake on the first received audio RTP packet instead of
            // always sleeping the full 500ms fallback, while keeping UIScreen.main.isCaptured == false.
            (false, audio_wakeup_rx)
        };

        let effective_policy = audio_only_warmup_policy(has_video, policy);
        let warmup_receipt = wait_for_hid_warmup(first_rtp_rx, effective_policy).await;
        Self {
            client,
            stop_ctx,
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
            keyframe_requested,
            keyframe_notify,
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

    /// Latest zero-decode RTP [`MotionReading`] when the HID gate has an active video stream.
    pub fn motion_reading(&self) -> Option<MotionReading> {
        self.health.lock().ok().and_then(|g| g.last_motion)
    }

    /// Request an immediate on-demand IDR keyframe via RTCP PLI+FIR on the active video stream.
    pub fn request_keyframe(&self) {
        self.keyframe_requested.store(true, Ordering::Release);
        self.keyframe_notify.notify_one();
    }

    pub fn subscribe_video(
        &self,
    ) -> (
        Option<LiveHevcFrame>,
        tokio::sync::broadcast::Receiver<LiveHevcFrame>,
    ) {
        let rx = self.video_tx.subscribe();
        let kf = self.latest_keyframe.lock().ok().and_then(|g| g.clone());
        self.request_keyframe();
        (kf, rx)
    }

    pub fn subscribe_audio(&self) -> tokio::sync::broadcast::Receiver<LiveAudioPacket> {
        self.audio_tx.subscribe()
    }

    pub async fn stop(mut self) {
        for t in self.drain_tasks.drain(..) {
            t.abort();
        }
        stop_stream_selectively_or_fallback(
            &mut self.client,
            self.stop_ctx.as_mut(),
            Duration::from_secs(5),
        )
        .await;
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
    stop_ctx: Option<StreamStopContext>,
}

impl ScreenMediaStream {
    pub fn has_video(&self) -> bool {
        self.video_udp.is_some()
    }

    pub fn is_audio_only(&self) -> bool {
        self.video_udp.is_none()
    }

    pub async fn stop(mut self) {
        stop_stream_selectively_or_fallback(
            &mut self.client,
            self.stop_ctx.as_mut(),
            Duration::from_secs(5),
        )
        .await;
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
    display_service_port: u16,
    receiver_ip: String,
    sender_ip: String,
    audio_port: u16,
    call_info: CallInfoBlob,
    client_session_id: uuid::Uuid,
    audio_remote_ssrc: u32,
    video_local_ssrc: Option<u32>,
    video_remote_ssrc: u32,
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
        let reply = self.client.start_media_stream(audio_params).await?;
        if let Some(remote_ssrc) = extract_remote_ssrc_from_start_response(&reply) {
            self.audio_remote_ssrc = remote_ssrc;
        }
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
        self.video_local_ssrc = Some(our_ssrc);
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
        let reply = self.client.start_media_stream(video_params).await?;
        if let Some(remote_ssrc) = extract_remote_ssrc_from_start_response(&reply) {
            self.video_remote_ssrc = remote_ssrc;
        }
        Ok(video_udp)
    }

    async fn stop_on_error(&mut self) {
        if self.audio_remote_ssrc != 0 {
            let mut adapter_clone = self.adapter.clone();
            if stop_media_streams_by_ssrc(
                &mut adapter_clone,
                self.display_service_port,
                &[self.audio_remote_ssrc],
                Duration::from_secs(3),
            )
            .await
            .is_ok()
            {
                return;
            }
        }
        let _ = tokio::time::timeout(Duration::from_secs(3), self.client.stop_media_stream()).await;
    }
}

async fn start_screen_media_stream_inner(
    adapter: &mut AdapterHandle,
    handshake: &mut RsdHandshake,
    display_id: i64,
    mode: DisplayStreamMode,
) -> ProtocolResult<ScreenMediaStream> {
    let svc_name = DISPLAY_SERVICE_NAME;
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
    let adapter_for_stop = adapter.clone();

    let mut negotiator = LiveDisplayNegotiator {
        svc_name,
        adapter,
        client: &mut client,
        display_id,
        display_service_port: port,
        receiver_ip,
        sender_ip,
        audio_port,
        call_info,
        client_session_id,
        audio_remote_ssrc: 0,
        video_local_ssrc: None,
        video_remote_ssrc: 0,
    };
    let video_udp = negotiate_media_stream(mode, &mut negotiator).await?;

    let session_id_str = client_session_id.to_string();
    let initial_ssrcs: Vec<u32> = [negotiator.audio_remote_ssrc, negotiator.video_remote_ssrc]
        .into_iter()
        .filter(|&s| s != 0)
        .collect();
    if !initial_ssrcs.is_empty() {
        upsert_display_stream_marker(
            &default_display_stream_markers_path(),
            &session_id_str,
            &initial_ssrcs,
        );
    }

    let stop_ctx = StreamStopContext {
        adapter: adapter_for_stop,
        display_service_port: port,
        client_session_id: session_id_str,
        video_local_ssrc: negotiator.video_local_ssrc,
        audio_remote_ssrc: Arc::new(AtomicU32::new(negotiator.audio_remote_ssrc)),
        video_remote_ssrc: Arc::new(AtomicU32::new(negotiator.video_remote_ssrc)),
        video_peer_port: 50001,
    };

    Ok(ScreenMediaStream {
        client,
        audio_udp,
        video_udp,
        stop_ctx: Some(stop_ctx),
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
    loss_stats: Arc<std::sync::Mutex<RtpPacketLossStats>>,
    video_tx: tokio::sync::broadcast::Sender<LiveHevcFrame>,
    audio_tx: tokio::sync::broadcast::Sender<LiveAudioPacket>,
    latest_keyframe: Arc<std::sync::Mutex<Option<LiveHevcFrame>>>,
    keyframe_requested: Arc<AtomicBool>,
    keyframe_notify: Arc<tokio::sync::Notify>,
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
            mut stop_ctx,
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
        let loss_stats = Arc::new(std::sync::Mutex::new(RtpPacketLossStats::default()));
        let (video_tx, _) = tokio::sync::broadcast::channel(32);
        let (audio_tx, _) = tokio::sync::broadcast::channel(256);
        let latest_keyframe = Arc::new(std::sync::Mutex::new(None));
        let keyframe_requested = Arc::new(AtomicBool::new(false));
        let keyframe_notify = Arc::new(tokio::sync::Notify::new());
        let audio_remote_ssrc = stop_ctx.as_ref().map(|c| Arc::clone(&c.audio_remote_ssrc));
        let marker_session_id = stop_ctx.as_ref().map(|c| c.client_session_id.clone());
        let audio_task = spawn_audio_tap(
            audio_udp,
            audio_tx.clone(),
            None,
            None,
            audio_remote_ssrc,
            marker_session_id.clone(),
            None,
        );

        let stop_bg = Arc::clone(&stop_flag);
        let status_bg = Arc::clone(&status);
        let health_bg = Arc::clone(&health);
        let loss_stats_bg = Arc::clone(&loss_stats);
        let video_tx_bg = video_tx.clone();
        let latest_kf_bg = Arc::clone(&latest_keyframe);
        let kf_req_bg = Arc::clone(&keyframe_requested);
        let kf_notify_bg = Arc::clone(&keyframe_notify);

        let task = tokio::spawn(async move {
            let Some(video_udp) = video_udp else {
                let mut st = status_bg.lock().await;
                st.recording = false;
                st.error =
                    Some("cannot record screen from an audio-only DisplayService stream".into());
                stop_stream_selectively_or_fallback(
                    &mut client,
                    stop_ctx.as_mut(),
                    Duration::from_secs(5),
                )
                .await;
                return;
            };
            let started = Instant::now();
            let max_dur = sanitize_max_recording_duration(max_seconds);
            let mut depacketizer = HevcDepacketizer::new();
            let mut motion_meter = MotionMeter::default();
            let mut rctl_watchdog = RctlFreezeWatchdog::default();
            let mut keyframe_watchdog = KeyframeStallWatchdog::new(DEFAULT_KEYFRAME_STALL_TIMEOUT);
            let mut loss_tracker = RtpPacketLossTracker::new_at(started);
            let local_ssrc = stop_ctx
                .as_ref()
                .and_then(|c| c.video_local_ssrc)
                .unwrap_or_else(|| uuid::Uuid::new_v4().as_u128() as u32);
            let video_remote_ssrc_slot =
                stop_ctx.as_ref().map(|c| Arc::clone(&c.video_remote_ssrc));
            let initial_remote_ssrc = video_remote_ssrc_slot
                .as_ref()
                .map(|a| a.load(Ordering::Acquire))
                .unwrap_or(0);
            let mut peer_port = stop_ctx
                .as_ref()
                .map(|c| c.video_peer_port)
                .unwrap_or(50001);
            let cname = marker_session_id
                .clone()
                .unwrap_or_else(|| "agent-iphone".to_string());
            let mut rtcp_stats =
                RtcpReceiverStats::new_at(local_ssrc, initial_remote_ssrc, cname, started);
            let mut params: Option<ParameterSets> = None;
            let create_path = output_path.clone();
            let mut writer =
                match tokio::task::spawn_blocking(move || Mp4Writer::create(&create_path)).await {
                    Ok(Ok(w)) => w,
                    Ok(Err(err)) => {
                        let mut st = status_bg.lock().await;
                        st.recording = false;
                        st.error = Some(err.to_string());
                        stop_stream_selectively_or_fallback(
                            &mut client,
                            stop_ctx.as_mut(),
                            Duration::from_secs(5),
                        )
                        .await;
                        return;
                    }
                    Err(join_err) => {
                        let mut st = status_bg.lock().await;
                        st.recording = false;
                        st.error = Some(format!("MP4 writer open task failed: {join_err}"));
                        stop_stream_selectively_or_fallback(
                            &mut client,
                            stop_ctx.as_mut(),
                            Duration::from_secs(5),
                        )
                        .await;
                        return;
                    }
                };
            let mut last_ts: Option<u32> = None;
            let mut last_frame_at: Option<Instant> = None;
            let mut packets: u64 = 0;
            let mut last_rctl_sent = started;
            let mut last_liveness_sent = started;
            let mut last_keyframe_at = started;
            let mut last_periodic_fir_at = started;
            let mut last_on_demand_fir_at: Option<Instant> = None;
            let mut marker_recorded = initial_remote_ssrc != 0;

            while !stop_bg.load(Ordering::SeqCst) {
                let now = Instant::now();
                if let Some(limit) = max_dur {
                    if now.saturating_duration_since(started) >= limit {
                        break;
                    }
                }
                if kf_req_bg.swap(false, Ordering::AcqRel)
                    && last_on_demand_fir_at
                        .map(|t| now.saturating_duration_since(t) >= ON_DEMAND_KEYFRAME_COOLDOWN)
                        .unwrap_or(true)
                    && let Some(kf_req) = rtcp_stats.build_pli_fir_packet(now)
                {
                    last_on_demand_fir_at = Some(now);
                    last_periodic_fir_at = now;
                    debug!("recording requesting on-demand IDR keyframe via PLI+FIR");
                    let _ = video_udp.send_to(peer_port, kf_req).await;
                }
                if now.saturating_duration_since(last_rctl_sent) >= VIDEO_RCTL_INTERVAL {
                    last_rctl_sent = now;
                    let rctl = rtcp_stats.build_rctl(now);
                    let _ = video_udp.send_to(peer_port, rctl.to_vec()).await;
                }
                if now.saturating_duration_since(last_liveness_sent) >= VIDEO_LIVENESS_INTERVAL {
                    last_liveness_sent = now;
                    let liveness = rtcp_stats.build_liveness_packet(now);
                    let _ = video_udp.send_to(peer_port, liveness).await;
                    let needs_periodic_kf = now.saturating_duration_since(last_keyframe_at)
                        >= PERIODIC_RECORDING_KEYFRAME_INTERVAL
                        && now.saturating_duration_since(last_periodic_fir_at)
                            >= PERIODIC_RECORDING_KEYFRAME_INTERVAL;
                    if (rtcp_stats.should_send_stall_recovery(now) || needs_periodic_kf)
                        && let Some(kf_req) = rtcp_stats.build_pli_fir_packet(now)
                    {
                        last_periodic_fir_at = now;
                        debug!(
                            "recording requesting IDR keyframe via PLI+FIR (periodic={needs_periodic_kf})"
                        );
                        let _ = video_udp.send_to(peer_port, kf_req).await;
                    }
                }

                let recv_res = tokio::select! {
                    biased;
                    _ = kf_notify_bg.notified() => continue,
                    res = tokio::time::timeout(VIDEO_RCTL_INTERVAL, video_udp.recv()) => res,
                };
                match recv_res {
                    Ok(Ok(dg)) => {
                        let recv_now = Instant::now();
                        if dg.source_port != 0 {
                            peer_port = dg.source_port;
                        }
                        if is_rtcp(&dg.data) {
                            if let Some(sr_ssrc) = rtcp_stats.on_rtcp_packet(&dg.data, recv_now)
                                && sr_ssrc != 0
                                && let Some(ref slot) = video_remote_ssrc_slot
                            {
                                slot.store(sr_ssrc, Ordering::Release);
                                if !marker_recorded {
                                    marker_recorded = true;
                                    if let Some(ref sid) = marker_session_id {
                                        upsert_display_stream_marker(
                                            &default_display_stream_markers_path(),
                                            sid,
                                            &[sr_ssrc],
                                        );
                                    }
                                }
                            }
                            continue;
                        }
                        let Some(pkt) = RtpPacket::parse(&dg.data) else {
                            continue;
                        };
                        packets += 1;
                        if pkt.ssrc != 0
                            && let Some(ref slot) = video_remote_ssrc_slot
                        {
                            let prev = slot.swap(pkt.ssrc, Ordering::AcqRel);
                            if prev != pkt.ssrc && !marker_recorded {
                                marker_recorded = true;
                                if let Some(ref sid) = marker_session_id {
                                    upsert_display_stream_marker(
                                        &default_display_stream_markers_path(),
                                        sid,
                                        &[pkt.ssrc],
                                    );
                                }
                            }
                        }
                        let newly_lost = loss_tracker.record_seq(pkt.sequence_number, recv_now);
                        if newly_lost > 0 || packets.is_multiple_of(64) {
                            if let Ok(mut slot) = loss_stats_bg.lock() {
                                *slot = loss_tracker.stats();
                            }
                        }
                        if rtcp_stats.on_rtp_packet(pkt.ssrc, pkt.sequence_number, recv_now)
                            && let Some(kf_req) = rtcp_stats.build_pli_fir_packet(recv_now)
                        {
                            debug!(
                                "recording RTP discontinuity ({newly_lost} lost); sending PLI+FIR"
                            );
                            let _ = video_udp.send_to(peer_port, kf_req).await;
                        }
                        if pkt.marker {
                            let ack = build_frame_ack(local_ssrc, pkt.timestamp);
                            let _ = video_udp.send_to(peer_port, ack).await;
                        }
                        if rctl_watchdog.record_packet(pkt.timestamp) {
                            warn!(
                                "HEVC RCTL freeze detected at {packets} packets; resetting depacketizer"
                            );
                            depacketizer = HevcDepacketizer::new();
                            rctl_watchdog.mark_recovered();
                            if let Some(kf_req) = rtcp_stats.build_pli_fir_packet(recv_now) {
                                let _ = video_udp.send_to(peer_port, kf_req).await;
                            }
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
                        let nals: Vec<&[u8]> = split_annex_b_nals(&annex_b)
                            .into_iter()
                            .map(strip_display_service_hevc_footer)
                            .collect();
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
                        rtcp_stats.on_frame_emitted(recv_now);
                        keyframe_watchdog.record_frame(is_key, recv_now);
                        let motion: MotionReading = motion_meter.observe(sample.len(), is_key);
                        if let Some(prev_ts) = last_ts {
                            let delta = guarded_rtp_timestamp_delta(prev_ts, pkt.timestamp);
                            writer.set_last_duration(delta);
                        }
                        if let Err(err) = writer.append(&sample, is_key) {
                            warn!("MP4 append failed: {err}");
                            break;
                        }
                        last_ts = Some(pkt.timestamp);
                        last_frame_at = Some(recv_now);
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
                                last_keyframe_at = recv_now;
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

            let final_loss = loss_tracker.stats();
            if let Ok(mut slot) = loss_stats_bg.lock() {
                *slot = final_loss;
            }
            if final_loss.lost_packets > 0 {
                warn!(
                    "HEVC recording observed {} lost RTP packet(s) out of {} (first loss at {:?}s)",
                    final_loss.lost_packets, final_loss.total_packets, final_loss.first_loss_s
                );
            }

            let frames = writer.frames();
            let keyframes = writer.keyframes();
            let final_dur = last_frame_at
                .map(|t| ticks_from_duration(t.elapsed(), DEFAULT_TIMESCALE))
                .unwrap_or(DEFAULT_TIMESCALE / 30);
            let params_for_finish = params.clone();
            let finalize_res = tokio::task::spawn_blocking(move || {
                if let Some(ref ps) = params_for_finish {
                    if frames > 0 {
                        writer.set_last_duration(final_dur);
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
                }
            })
            .await
            .unwrap_or_else(|e| Err(ProtocolError::Mp4(format!("MP4 finalize task failed: {e}"))));

            stop_stream_selectively_or_fallback(
                &mut client,
                stop_ctx.as_mut(),
                Duration::from_secs(5),
            )
            .await;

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
            loss_stats,
            video_tx,
            audio_tx,
            latest_keyframe,
            keyframe_requested,
            keyframe_notify,
            audio_task: Some(audio_task),
            task: Some(task),
        }
    }

    pub async fn status(&self) -> RecordingStatus {
        self.status.lock().await.clone()
    }

    /// Return the current RTP sequence-number packet loss statistics for this recording.
    pub fn packet_loss(&self) -> RtpPacketLossStats {
        self.loss_stats.lock().map(|g| *g).unwrap_or_default()
    }

    pub async fn stream_health(&self) -> StreamHealth {
        self.health.lock().await.clone()
    }

    pub async fn motion_reading(&self) -> Option<MotionReading> {
        self.health.lock().await.last_motion
    }

    /// Request an immediate on-demand IDR keyframe via RTCP PLI+FIR on the active video stream.
    pub fn request_keyframe(&self) {
        self.keyframe_requested.store(true, Ordering::Release);
        self.keyframe_notify.notify_one();
    }

    pub fn subscribe_video(
        &self,
    ) -> (
        Option<LiveHevcFrame>,
        tokio::sync::broadcast::Receiver<LiveHevcFrame>,
    ) {
        let rx = self.video_tx.subscribe();
        let kf = self.latest_keyframe.lock().ok().and_then(|g| g.clone());
        self.request_keyframe();
        (kf, rx)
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
            loss_stats: Arc::new(std::sync::Mutex::new(RtpPacketLossStats::default())),
            video_tx,
            audio_tx,
            latest_keyframe: Arc::new(std::sync::Mutex::new(None)),
            keyframe_requested: Arc::new(AtomicBool::new(false)),
            keyframe_notify: Arc::new(tokio::sync::Notify::new()),
            audio_task: Some(audio_task),
            task: Some(video_task),
        };
        assert!(!rec.keyframe_requested.load(Ordering::Acquire));
        let (_kf, _rx) = rec.subscribe_video();
        assert!(
            rec.keyframe_requested.load(Ordering::Acquire),
            "subscribe_video must flag an on-demand PLI+FIR keyframe request"
        );
        drop(rec);
        tokio::task::yield_now().await;

        assert!(stop_flag.load(Ordering::SeqCst));
        assert!(audio_abort.is_finished());
        assert!(video_abort.is_finished());
    }

    #[test]
    fn avconference_rctl_masks_12bit_counter_past_4096_and_uses_1024hz_clock() {
        // Test right across the 4,096-packet freeze boundary and 65,535-packet wrap.
        for packets in [0u32, 4095, 4096, 4097, 8192, 65_535, 65_536, 70_000] {
            let clock = rctl_clock_1024hz(Duration::from_millis(1_000));
            assert_eq!(clock, 1024);
            let pkt = build_avconference_rctl(0x1122_3344, packets, 16, clock, 6_000);
            assert_eq!(&pkt[0..4], &[0x80, 0xCC, 0x00, 0x07]);
            assert_eq!(&pkt[4..8], &0x1122_3344u32.to_be_bytes());
            assert_eq!(&pkt[8..12], b"RCTL");

            let body = &pkt[12..32];
            assert_eq!(&body[0..4], &[0x85, 0x00, 0x00, 0x04]);
            let pkt16 = u16::from_be_bytes([body[4], body[5]]);
            assert_eq!(pkt16, (packets & 0xFFFF) as u16);
            assert_eq!(u16::from_be_bytes([body[10], body[11]]), 16);
            assert_eq!(u16::from_be_bytes([body[12], body[13]]), 1024);
            assert_eq!(u16::from_be_bytes([body[14], body[15]]), 0);

            // Critical W1-2 invariant: top 4 bits (burstyLoss[15:12]) MUST ALWAYS BE ZERO!
            let masked_field = u16::from_be_bytes([body[16], body[17]]);
            assert_eq!(
                masked_field & 0xF000,
                0,
                "burstyLoss[15:12] must remain 0 at packets={packets}"
            );
            assert_eq!(masked_field, (packets & 0x0FFF) as u16);
            assert_eq!(u16::from_be_bytes([body[18], body[19]]), 6_000);
        }
    }

    #[test]
    fn rtcp_receiver_stats_enforces_1s_discontinuity_and_3s_stall_pli_fir_recovery() {
        let t0 = Instant::now();
        let mut stats = RtcpReceiverStats::new_at(0xAAAA_0001, 0, "test-cname", t0);

        // First packet learns remote_ssrc, no discontinuity.
        assert!(!stats.on_rtp_packet(0xBBBB_0002, 100, t0 + Duration::from_millis(10)));
        assert_eq!(stats.remote_ssrc(), 0xBBBB_0002);

        // In-order packet: no discontinuity.
        assert!(!stats.on_rtp_packet(0xBBBB_0002, 101, t0 + Duration::from_millis(20)));

        // Gap (101 -> 105): triggers immediate PLI+FIR request.
        assert!(stats.on_rtp_packet(0xBBBB_0002, 105, t0 + Duration::from_millis(30)));
        let kf1 = stats
            .build_pli_fir_packet(t0 + Duration::from_millis(30))
            .expect("should build compound RR+SDES+PLI+FIR");
        assert!(is_rtcp(&kf1));

        // Another gap 200ms later is suppressed by DISCONTINUITY_FIR_COOLDOWN (1s).
        assert!(!stats.on_rtp_packet(0xBBBB_0002, 110, t0 + Duration::from_millis(230)));

        // After 1s cooldown, another gap triggers PLI+FIR again.
        assert!(stats.on_rtp_packet(0xBBBB_0002, 115, t0 + Duration::from_millis(1_100)));
        let _ = stats.build_pli_fir_packet(t0 + Duration::from_millis(1_100));

        // Frame emitted at 1.2s resets stall timer.
        stats.on_frame_emitted(t0 + Duration::from_millis(1_200));
        assert!(!stats.should_send_stall_recovery(t0 + Duration::from_millis(3_900)));
        // 3s after last frame (4.2s): stall recovery fires.
        assert!(stats.should_send_stall_recovery(t0 + Duration::from_millis(4_200)));
        let _ = stats.build_pli_fir_packet(t0 + Duration::from_millis(4_200));
        // Cooldown prevents re-firing before another 3s.
        assert!(!stats.should_send_stall_recovery(t0 + Duration::from_millis(5_500)));
        assert!(stats.should_send_stall_recovery(t0 + Duration::from_millis(7_200)));
    }

    #[test]
    fn rtp_packet_loss_tracker_counts_gaps_across_u16_wrap_and_ignores_reorders() {
        let t0 = Instant::now();
        let mut tracker = RtpPacketLossTracker::new_at(t0);

        assert_eq!(tracker.record_seq(65534, t0 + Duration::from_millis(10)), 0);
        assert_eq!(tracker.record_seq(65535, t0 + Duration::from_millis(20)), 0);
        // Wraparound to 0 with zero loss.
        assert_eq!(tracker.record_seq(0, t0 + Duration::from_millis(30)), 0);
        assert_eq!(tracker.stats().lost_packets, 0);
        assert_eq!(tracker.stats().first_loss_s, None);

        // Late/reordered packet (65535) must not falsely count as loss.
        assert_eq!(tracker.record_seq(65535, t0 + Duration::from_millis(35)), 0);
        assert_eq!(tracker.stats().lost_packets, 0);

        // Drop packets 1, 2, 3 (arrive 4): 3 lost packets, first_loss_s recorded.
        assert_eq!(tracker.record_seq(4, t0 + Duration::from_millis(500)), 3);
        let st = tracker.stats();
        assert_eq!(st.total_packets, 5);
        assert_eq!(st.lost_packets, 3);
        assert!(st.first_loss_s.is_some_and(|s| (s - 0.5).abs() < 0.01));
    }

    #[test]
    fn selective_stop_media_stream_xpc_uses_stop_all_false_and_uint64_identifiers() {
        let xpc =
            build_selective_stop_media_stream_xpc(&[0x1234_5678, 0, 0xABCD_EF01, 0x1234_5678]);
        let XPCObject::Dictionary(root) = xpc else {
            panic!("expected XPC dictionary");
        };
        assert_eq!(
            root.get("CoreDevice.CoreDeviceDDIProtocolVersion"),
            Some(&XPCObject::Int64(2))
        );
        assert_eq!(
            root.get("CoreDevice.featureIdentifier"),
            Some(&XPCObject::String(
                "com.apple.coredevice.feature.stopmediastream".into()
            ))
        );
        assert_eq!(
            root.get("CoreDevice.actionIdentifier"),
            Some(&XPCObject::String(
                "com.apple.coredevice.action.mediastreamstop".into()
            ))
        );
        let Some(XPCObject::Dictionary(input)) = root.get("CoreDevice.input") else {
            panic!("expected CoreDevice.input dictionary");
        };
        assert_eq!(input.get("stopAll"), Some(&XPCObject::Bool(false)));
        let Some(XPCObject::Array(ids)) = input.get("identifiers") else {
            panic!("expected identifiers array");
        };
        assert_eq!(
            ids,
            &vec![
                XPCObject::UInt64(0x1234_5678),
                XPCObject::UInt64(0xABCD_EF01),
            ]
        );
    }

    #[test]
    fn extract_remote_ssrc_from_start_response_handles_direct_and_nested_keys() {
        let mut inner = plist::Dictionary::new();
        inner.insert(
            "streamIdentifier".into(),
            plist::Value::Integer(0xDEAD_BEEFu64.into()),
        );
        let mut root = plist::Dictionary::new();
        root.insert("output".into(), plist::Value::Dictionary(inner));
        assert_eq!(
            extract_remote_ssrc_from_start_response(&plist::Value::Dictionary(root)),
            Some(0xDEAD_BEEF)
        );
    }

    #[test]
    fn collect_orphan_stream_ssrcs_reaps_dead_and_stale_but_keeps_live_siblings() {
        let now = 100_000_000u64;
        let ttl = 60_000u64;
        let markers = vec![
            DisplayStreamMarker {
                pid: 1001,
                session_id: "live".into(),
                ssrcs: vec![111, 222],
                created_unix_ms: now - 5_000,
            },
            DisplayStreamMarker {
                pid: 2002,
                session_id: "crashed".into(),
                ssrcs: vec![333, 444],
                created_unix_ms: now - 5_000,
            },
            DisplayStreamMarker {
                pid: 3003,
                session_id: "stale".into(),
                ssrcs: vec![555],
                created_unix_ms: now - 120_000,
            },
        ];
        let (orphans, live) =
            collect_orphan_stream_ssrcs(&markers, |pid| pid == 1001 || pid == 3003, now, ttl);
        assert_eq!(orphans, vec![333, 444, 555]);
        assert_eq!(live.len(), 1);
        assert_eq!(live[0].session_id, "live");
    }

    #[tokio::test]
    async fn audio_only_warmup_wakes_fast_on_first_audio_packet_and_caps_silent_fallback() {
        let base = HidWarmupPolicy::default();
        let tuned = audio_only_warmup_policy(false, base);
        assert_eq!(tuned.first_rtp_timeout, Duration::from_millis(250));
        assert_eq!(tuned.post_rtp_settle, Duration::from_millis(120));
        assert_eq!(
            tuned.first_rtp_timeout + tuned.fallback_settle,
            base.fallback_settle
        );
        // Video-enabled policy passes through unchanged.
        assert_eq!(audio_only_warmup_policy(true, base), base);

        let (tx, rx) = tokio::sync::oneshot::channel();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(5)).await;
            let _ = tx.send(());
        });
        let receipt = wait_for_hid_warmup(
            Some(rx),
            audio_only_warmup_policy(
                false,
                HidWarmupPolicy {
                    first_rtp_timeout: Duration::from_millis(200),
                    post_rtp_settle: Duration::from_millis(15),
                    fallback_settle: Duration::from_millis(400),
                    ..HidWarmupPolicy::instant_for_tests()
                },
            ),
        )
        .await;
        assert!(receipt.first_rtp_received);
        assert_eq!(receipt.settle_applied_ms, 15);
        assert_eq!(
            receipt.source,
            crate::verified_input::HidWarmupSource::FirstRtpPacket
        );
    }

    #[test]
    fn strips_display_service_14_byte_hevc_vcl_footer_and_classifies_9022() {
        // Coded-slice IDR NAL (type 19 -> header byte0 = 19 << 1 = 0x26) + payload + 14-byte footer
        let mut idr_with_footer = vec![0x26, 0x01, 0xaa, 0xbb, 0xcc];
        idr_with_footer.extend_from_slice(&DISPLAY_SERVICE_HEVC_SLICE_FOOTER);
        assert_eq!(
            strip_display_service_hevc_footer(&idr_with_footer),
            &[0x26, 0x01, 0xaa, 0xbb, 0xcc]
        );

        // Non-VCL SPS NAL (type 33 -> header byte0 = 33 << 1 = 0x42) is never stripped
        let mut sps_with_same_bytes = vec![0x42, 0x01, 0x11];
        sps_with_same_bytes.extend_from_slice(&DISPLAY_SERVICE_HEVC_SLICE_FOOTER);
        assert_eq!(
            strip_display_service_hevc_footer(&sps_with_same_bytes),
            sps_with_same_bytes.as_slice()
        );

        // Classification of CoreDevice 9022 media-in-use errors
        assert_eq!(
            classify_display_service_error("CoreDevice error 9022: media in use"),
            DisplayServiceErrorKind::MediaSensorInUse
        );
        assert_eq!(
            classify_display_service_error("DisplayService start timed out"),
            DisplayServiceErrorKind::Timeout
        );
        assert_eq!(
            classify_display_service_error("media stream server is not active"),
            DisplayServiceErrorKind::StreamInactive
        );
        assert_eq!(
            classify_display_service_error("unexpected XPC EOF"),
            DisplayServiceErrorKind::Other
        );
    }
}
